"""Nested hyperparameter tuning with Optuna.

``tune_lgbm`` must be given a fold's fit rows only. It splits them once more into an
inner training part and a later, purged inner validation part, and searches for the
parameters with the lowest validation log loss. The test block (and the calibration
slice) play no part in the search.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from wintrader.config import ModelConfig, TuningConfig

optuna.logging.set_verbosity(optuna.logging.WARNING)


def search_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 800, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
    }


def tune_lgbm(x: pd.DataFrame, y: pd.Series, horizon: int, cfg: TuningConfig,
              model_cfg: ModelConfig) -> tuple[dict[str, Any], float]:
    """Return (best LightGBM parameters merged over the defaults, best inner log loss)."""
    n_val = int(len(x) * cfg.inner_validation_fraction)
    train = slice(0, len(x) - n_val - horizon)
    val = slice(len(x) - n_val, len(x))
    x_tr, y_tr = x.iloc[train], y.iloc[train].astype(int)
    x_va, y_va = x.iloc[val], y.iloc[val].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = {**model_cfg.lgbm, **search_space(trial), "random_state": model_cfg.seed}
        p = lgb.LGBMClassifier(**params).fit(x_tr, y_tr).predict_proba(x_va)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y_va * np.log(p) + (1 - y_va) * np.log(1 - p)))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=model_cfg.seed)
    )
    study.enqueue_trial({k: model_cfg.lgbm[k] for k in (
        "n_estimators", "learning_rate", "num_leaves", "min_child_samples", "colsample_bytree",
        "subsample", "reg_lambda") if k in model_cfg.lgbm})  # the defaults compete too
    study.optimize(objective, n_trials=cfg.n_trials)
    return {**model_cfg.lgbm, **study.best_params}, float(study.best_value)
