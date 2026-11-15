"""Walk-forward evaluation and live forecasting.

All reported numbers come from out-of-sample predictions: each test block is predicted
by models fitted and calibrated strictly on earlier, purged data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.backtest import overlap_position, run_backtest, signal_from_proba
from wintrader.config import AppConfig
from wintrader.cv import final_split, walk_forward_splits
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.build import build_feature_matrix
from wintrader.features.indicators import ema
from wintrader.features.inputs import FeatureInputs
from wintrader.holdout import guard_development
from wintrader.models.gbm import HorizonModel, quantile_columns
from wintrader.regime import confidence_label, regime_labels
from wintrader.targets import TARGET_PREFIX, build_targets, horizon_targets

log = logging.getLogger(__name__)


@dataclass
class HorizonResult:
    horizon: str
    bars: int
    predictions: pd.DataFrame
    metrics: dict[str, Any]


def make_dataset(inputs: FeatureInputs, cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features X and targets Y on the same index, warm-up rows removed.

    Raises HoldoutAccessError if the inputs reach into the final-test holdout."""
    guard_development(inputs.ohlcv.index, cfg, "feature inputs")
    x, registry = build_feature_matrix(inputs, cfg)
    y = build_targets(inputs.ohlcv, cfg.targets)
    log.info("built %d features in %d groups", len(registry),
             registry.to_frame()["group"].nunique())
    leaked = [c for c in x.columns if c.startswith(TARGET_PREFIX)]
    if leaked:
        raise RuntimeError(f"target columns found in feature matrix: {leaked}")
    w = cfg.cv.warmup_bars
    return x.iloc[w:], y.iloc[w:]


def _fit_model(
    x: pd.DataFrame, y: pd.DataFrame, fit: np.ndarray, calib: np.ndarray, cfg: AppConfig
) -> HorizonModel:
    return HorizonModel(cfg.model, cfg.targets.quantiles).fit(
        x.iloc[fit], y.iloc[fit], x.iloc[calib], y.iloc[calib]
    )


def walk_forward_predictions(
    x: pd.DataFrame, y_all: pd.DataFrame, name: str, cfg: AppConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample predictions for one horizon, joined with the outcomes (``y_*``),
    plus the direction model's gain importance per fold (rows = folds, each summing to
    1). The importance is measured on each fold's own training rows."""
    guard_development(x.index, cfg, "evaluation data")
    h = cfg.targets.horizons[name]
    y = horizon_targets(y_all, name)
    qcols = quantile_columns(cfg.targets.quantiles)
    parts: list[pd.DataFrame] = []
    gains: list[pd.Series] = []
    for i, fold in enumerate(walk_forward_splits(len(x), h, cfg.cv)):
        model = _fit_model(x, y, fold.fit, fold.calib, cfg)
        pred = model.predict(x.iloc[fold.test])
        gain = model.direction.clf.booster_.feature_importance(importance_type="gain")
        gains.append(pd.Series(gain / max(gain.sum(), 1e-12), index=x.columns, name=i))
        # Unconditional baselines estimated on this fold's training data only.
        y_train = y.iloc[np.concatenate([fold.fit, fold.calib])]
        pred["base_p_up"] = y_train["up"].mean()
        for q, col in zip(cfg.targets.quantiles, qcols, strict=True):
            pred[f"base_{col}"] = y_train["ret"].quantile(q)
        pred["fold"] = i
        parts.append(pred)
    if not parts:
        raise ValueError(f"not enough data for a single walk-forward fold at horizon {name}")
    return pd.concat(parts).join(y.add_prefix("y_")), pd.DataFrame(gains)


def evaluate_horizon(
    x: pd.DataFrame, y_all: pd.DataFrame, close: pd.Series, name: str, cfg: AppConfig
) -> HorizonResult:
    h = cfg.targets.horizons[name]
    preds, _ = walk_forward_predictions(x, y_all, name, cfg)
    preds["regime"] = regime_labels(close, cfg.regime).reindex(preds.index)
    return HorizonResult(name, h, preds, _metrics(preds, close, name, h, cfg))


def _metrics(
    preds: pd.DataFrame, close: pd.Series, name: str, h: int, cfg: AppConfig
) -> dict[str, Any]:
    qs, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    log_c = np.log(close)
    # Baseline signals: all trailing, known at the close of the decision bar.
    persistence = (log_c.diff(h) > 0).astype(float).reindex(preds.index)
    ma_up = (ema(close, cfg.strategy.ma_fast) > ema(close, cfg.strategy.ma_slow)).astype(float)
    ma_up = ma_up.reindex(preds.index)
    reversal = (log_c.diff() < 0).astype(float).reindex(preds.index)  # fade the last bar
    # Naive vol: trailing realised vol scaled to the horizon. The window is floored so
    # that short horizons are not compared against a single noisy squared return.
    w = max(h, cfg.evaluation.naive_vol_min_window)
    naive_vol = np.sqrt((log_c.diff() ** 2).rolling(w).mean() * h).reindex(preds.index)

    ev = preds.dropna(subset=["y_ret"])  # tail rows have no outcome yet
    yu, yr, yv = (ev[c].to_numpy() for c in ("y_up", "y_ret", "y_vol"))
    p = ev["p_up"].to_numpy()
    n_eff = len(ev) / h  # overlapping labels => far fewer independent samples
    acc = M.accuracy(yu, p)

    out: dict[str, Any] = {
        "n_oos": len(ev),
        "n_effective": round(n_eff, 1),
        "folds": int(preds["fold"].nunique()),
        "direction": {
            "accuracy": acc,
            "accuracy_se": float(np.sqrt(0.25 / n_eff)),
            "auc": M.auc(yu, p),
            "brier": M.brier(yu, p),
            "log_loss": M.log_loss(yu, p),
            "ece": M.expected_calibration_error(yu, p),
            "baseline_prior_accuracy": M.accuracy(yu, ev["base_p_up"].to_numpy() + 1e-9),
            "baseline_prior_brier": M.brier(yu, ev["base_p_up"].to_numpy()),
            "baseline_persistence_accuracy": M.accuracy(yu, persistence.loc[ev.index].to_numpy()),
            "baseline_ma_cross_accuracy": M.accuracy(yu, ma_up.loc[ev.index].to_numpy()),
            "baseline_reversal_accuracy": M.accuracy(yu, reversal.loc[ev.index].to_numpy()),
        },
        "quantiles": {
            "pinball": float(np.mean(
                [M.pinball(yr, ev[c].to_numpy(), q) for q, c in zip(qs, qcols, strict=True)]
            )),
            "baseline_unconditional_pinball": float(np.mean(
                [M.pinball(yr, ev[f"base_{c}"].to_numpy(), q)
                 for q, c in zip(qs, qcols, strict=True)]
            )),
            "nominal_coverage": qs[-1] - qs[0],
            "coverage": M.coverage(yr, ev[qcols[0]].to_numpy(), ev[qcols[-1]].to_numpy()),
            "mean_width": float((ev[qcols[-1]] - ev[qcols[0]]).mean()),
        },
        "volatility": {
            "qlike": M.qlike(yv, ev["vol"].to_numpy()),
            "rmse": M.rmse(yv, ev["vol"].to_numpy()),
            "baseline_naive_qlike": M.qlike(yv, naive_vol.loc[ev.index].to_numpy()),
            "baseline_naive_rmse": M.rmse(yv, naive_vol.loc[ev.index].to_numpy()),
        },
        "accuracy_by_regime": {
            str(k): {"n": len(g), "accuracy": M.accuracy(g["y_up"].to_numpy(), g["p_up"].to_numpy())}
            for k, g in ev.groupby("regime")
        },
    }

    # Strategies, all through the same cost model, over the full OOS span.
    rng = np.random.default_rng(cfg.model.seed)
    s = cfg.strategy
    short = -1.0 if s.allow_short else 0.0
    signals = {
        "model": signal_from_proba(preds["p_up"], s.entry_band, s.allow_short),
        "buy_hold": pd.Series(1.0, index=preds.index),
        "ma_cross": ma_up.where(ma_up > 0, short),
        "random": pd.Series(rng.choice([1.0, short], size=len(preds)), index=preds.index),
    }
    out["strategies_after_costs"] = {
        k: run_backtest(
            sig if k == "buy_hold" else overlap_position(sig, h),
            close, cfg.costs, cfg.evaluation.bars_per_year, s.execution_lag_bars,
        ).stats
        for k, sig in signals.items()
    }

    threshold = cfg.evaluation.leakage_accuracy_threshold.get(name, 0.60)
    out["suspected_leakage"] = bool(acc > threshold)
    if out["suspected_leakage"]:
        log.warning(
            "horizon %s: OOS accuracy %.3f > %.2f - treat as LEAKAGE until proven otherwise",
            name, acc, threshold,
        )
    return out


def evaluate_symbol(inputs: FeatureInputs, cfg: AppConfig) -> dict[str, HorizonResult]:
    ohlcv = inputs.ohlcv
    x, y = make_dataset(inputs, cfg)
    return {
        name: evaluate_horizon(x, y, ohlcv["close"], name, cfg) for name in cfg.targets.horizons
    }


def latest_forecast(inputs: FeatureInputs, cfg: AppConfig) -> dict[str, Any]:
    """Forecast from the most recent closed bar, training on every already-labelled row."""
    x, y_all = make_dataset(inputs, cfg)
    close = inputs.ohlcv["close"]
    regime = regime_labels(close, cfg.regime).iloc[-1]
    as_of = x.index[-1] + timeframe_to_timedelta(cfg.data.base_timeframe)
    horizons: dict[str, Any] = {}
    for name, h in cfg.targets.horizons.items():
        fit, calib = final_split(len(x), h, cfg.cv)
        model = _fit_model(x, horizon_targets(y_all, name), fit, calib, cfg)
        row = model.predict(x.iloc[[-1]]).iloc[0]
        horizons[name] = {
            **{k: float(v) for k, v in row.items()},
            "confidence": confidence_label(float(row["p_up"]), cfg.regime),
        }
    return {
        "as_of": as_of.isoformat(), "last_close": float(close.iloc[-1]),
        "regime": regime, "horizons": horizons,
    }
