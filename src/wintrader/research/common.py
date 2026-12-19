"""Shared machinery for the research studies: development data, a walk-forward loop
for direction models, and one metrics row per evaluated variant.

Every study runs on development data only; ``prepare`` goes through the holdout guard.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.backtest import overlap_position, run_backtest, signal_from_proba
from wintrader.config import AppConfig
from wintrader.cv import Fold, walk_forward_splits
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.build import build_feature_matrix
from wintrader.features.indicators import ema
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureRegistry
from wintrader.holdout import guard_development, guard_feature_inputs
from wintrader.models.gbm import DirectionModel
from wintrader.targets import build_targets, horizon_targets

# (fold number, fold, x, y_up) -> columns to train on for this fold
ColumnChooser = Callable[[int, Fold, pd.DataFrame, pd.Series], list[str]]


@dataclass
class DevData:
    symbol: str
    x: pd.DataFrame
    y: pd.DataFrame
    registry: FeatureRegistry
    ohlcv: pd.DataFrame

    @property
    def close(self) -> pd.Series:
        return self.ohlcv["close"]


def prepare(inputs: FeatureInputs, cfg: AppConfig, symbol: str) -> DevData:
    guard_feature_inputs(inputs, cfg, f"{symbol} research inputs")
    x, registry = build_feature_matrix(inputs, cfg)
    y = build_targets(inputs.ohlcv, cfg.targets)
    w = cfg.cv.warmup_bars
    return DevData(symbol, x.iloc[w:], y.iloc[w:], registry, inputs.ohlcv)


def walk_forward_direction(
    x: pd.DataFrame, y_h: pd.DataFrame, h: int, cfg: AppConfig,
    choose: ColumnChooser | None = None,
) -> pd.DataFrame:
    """Out-of-sample calibrated P(up) from a purged walk-forward. ``choose`` picks the
    training columns per fold and is only ever shown that fold's fit rows."""
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    guard_development(pd.DatetimeIndex(x.index) + base, cfg, "walk-forward data")
    observed = y_h[["ret", "up"]].notna().any(axis=1)
    guard_development(pd.DatetimeIndex(y_h.index[observed]) + (h + 1) * base,
                      cfg, "walk-forward outcomes")
    parts = []
    for i, fold in enumerate(walk_forward_splits(len(x), h, cfg.cv)):
        cols = list(x.columns) if choose is None else choose(i, fold, x, y_h["up"])
        model = DirectionModel(cfg.model).fit(
            x.iloc[fold.fit][cols], y_h["up"].iloc[fold.fit],
            x.iloc[fold.calib][cols], y_h["up"].iloc[fold.calib],
        )
        train_up = y_h["up"].iloc[np.concatenate([fold.fit, fold.calib])]
        parts.append(pd.DataFrame(
            {"p_up": model.predict(x.iloc[fold.test][cols]), "base_p_up": train_up.mean(),
             "fold": i}, index=x.index[fold.test],
        ))
    preds = pd.concat(parts)
    return preds.join(y_h[["ret", "up"]].add_prefix("y_"))


def strategy_stats(position: pd.Series, close: pd.Series, cfg: AppConfig,
                   fold: pd.Series | None = None) -> dict[str, float]:
    """After-cost performance plus the per-bar moments the Deflated Sharpe needs."""
    res = run_backtest(position, close, cfg.costs, cfg.evaluation.bars_per_year,
                       cfg.strategy.execution_lag_bars)
    net = res.net
    sd = net.std()
    out = {
        "total_return": res.stats["total_return"],
        "sharpe": res.stats["sharpe"],
        "sharpe_gross": res.stats["sharpe_gross"],
        "max_drawdown": res.stats["max_drawdown"],
        "turnover_per_year": res.stats["turnover_per_year"],
        "sr_bar": float(net.mean() / sd) if sd > 0 else 0.0,
        "skew": float(net.skew()) if sd > 0 else 0.0,
        "kurt": float(net.kurt() + 3) if sd > 0 else 3.0,
        "n_bars": len(net),
    }
    if fold is not None:
        per_fold = net.groupby(fold.reindex(net.index)).sum()
        out.update(fold_ret_mean=float(per_fold.mean()), fold_ret_std=float(per_fold.std()),
                   folds_profitable=float((per_fold > 0).mean()))
    return out


def traded_stats(signal: pd.Series, y_ret: pd.Series) -> dict[str, float]:
    """Coverage (share of bars with a position signal) and hit rate on those bars."""
    known = y_ret.notna()
    traded = (signal != 0) & known
    hits = np.sign(signal[traded]) == np.sign(y_ret[traded])
    return {
        "coverage": float(traded.sum() / max(1, known.sum())),
        "hit_rate": float(hits.mean()) if traded.any() else float("nan"),
    }


def direction_row(
    step: str, variant: str, symbol: str, horizon: str, h: int, preds: pd.DataFrame,
    close: pd.Series, cfg: AppConfig, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One summary row for a P(up) variant: forecast quality, fold-level spread, and the
    standard thresholded strategy after costs."""
    ev = preds.dropna(subset=["y_ret"])
    yu, p = ev["y_up"].to_numpy(), ev["p_up"].to_numpy()
    fold_acc = ev.groupby("fold").apply(
        lambda g: M.accuracy(g["y_up"].to_numpy(), g["p_up"].to_numpy())
    )
    signal = signal_from_proba(preds["p_up"], cfg.strategy.entry_band, cfg.strategy.allow_short)
    row: dict[str, Any] = {
        "step": step, "variant": variant, "symbol": symbol, "horizon": horizon,
        "n_oos": len(ev), "folds": int(ev["fold"].nunique()),
        "acc": M.accuracy(yu, p), "acc_se": float(np.sqrt(0.25 / (len(ev) / h))),
        "acc_fold_mean": float(fold_acc.mean()), "acc_fold_std": float(fold_acc.std()),
        "auc": M.auc(yu, p), "brier": M.brier(yu, p), "log_loss": M.log_loss(yu, p),
        "ece": M.expected_calibration_error(yu, p),
        "brier_prior": M.brier(yu, ev["base_p_up"].to_numpy()),
        **traded_stats(signal, preds["y_ret"]),
        **strategy_stats(overlap_position(signal, h), close, cfg, preds["fold"]),
    }
    row.update(extra or {})
    return row


def baseline_rows(symbol: str, horizon: str, h: int, preds: pd.DataFrame, close: pd.Series,
                  cfg: AppConfig) -> list[dict[str, Any]]:
    """Naive strategies over exactly the same out-of-sample bars and cost model."""
    idx, s = preds.index, cfg.strategy
    short = -1.0 if s.allow_short else 0.0
    ma_up = (ema(close, s.ma_fast) > ema(close, s.ma_slow)).reindex(idx)
    last_ret = np.log(close).diff().reindex(idx)
    rng = np.random.default_rng(cfg.model.seed)
    signals = {
        "buy_hold": pd.Series(1.0, index=idx),
        "ma_cross": pd.Series(np.where(ma_up, 1.0, short), index=idx),
        "reversal": pd.Series(np.where(last_ret < 0, 1.0, short), index=idx),  # fade last bar
        "random": pd.Series(rng.choice([1.0, short], size=len(idx)), index=idx),
    }
    rows = []
    for name, signal in signals.items():
        position = signal if name == "buy_hold" else overlap_position(signal, h)
        rows.append({
            "step": "baseline", "variant": name, "symbol": symbol, "horizon": horizon,
            **traded_stats(signal, preds["y_ret"]),
            **strategy_stats(position, close, cfg, preds["fold"]),
        })
    return rows


def save(rows: list[dict[str, Any]], cfg: AppConfig, name: str) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    path = Path(cfg.research.results_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    return table


# Result files holding traded model variants. Rows marked kind=baseline/reference are
# not counted as trials (references repeat a model already counted elsewhere).
TRIAL_FILES = ("ablation", "selection", "deadzone", "models_direction", "models_sequence",
               "models_regime", "models_tuning", "models_stable", "execution", "orderflow",
               "sizing")


def load_trials(cfg: AppConfig) -> pd.DataFrame:
    """Every traded model variant the research studies have evaluated so far."""
    d = Path(cfg.research.results_dir)
    frames = [pd.read_csv(d / f"{name}.csv") for name in TRIAL_FILES if (d / f"{name}.csv").exists()]
    if not frames:
        return pd.DataFrame(columns=["sr_bar"])
    trials = pd.concat(frames, ignore_index=True)
    if "kind" in trials:
        trials = trials[trials["kind"].fillna("model") == "model"].reset_index(drop=True)
    return trials


def horizon_y(data: DevData, horizon: str) -> pd.DataFrame:
    return horizon_targets(data.y, horizon)
