"""Experiment tracking with MLflow: one run per evaluated variant.

Every run records its parameters, its numeric metrics, a hash of the exact feature set
and a version stamp of the data it was computed on, so any number in a results table
can be traced back to what produced it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Iterable
from typing import Any

import pandas as pd

from wintrader.config import AppConfig

log = logging.getLogger(__name__)
_ID_COLUMNS = ("step", "variant", "model", "symbol", "horizon")


def tracking_uri(cfg: AppConfig) -> str:
    """WINTRADER_MLFLOW_URI (set by the deployment) wins over the config file.

    MLflow's own MLFLOW_TRACKING_URI is deliberately not used for this: MLflow writes
    that variable itself whenever a tracking URI is set, so it cannot tell a deployment
    setting from a leftover of an earlier call."""
    return os.environ.get("WINTRADER_MLFLOW_URI") or cfg.tracking.uri


def feature_set_hash(names: Iterable[str]) -> str:
    """Order-independent fingerprint of a feature set."""
    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]


def data_version(ohlcv: pd.DataFrame) -> str:
    """Fingerprint of the price history a result was computed on: span, row count and
    a checksum of the closes."""
    closes = pd.util.hash_pandas_object(ohlcv["close"], index=True).sum()
    stamp = f"{ohlcv.index[0]}|{ohlcv.index[-1]}|{len(ohlcv)}|{closes}"
    return hashlib.sha1(stamp.encode()).hexdigest()[:12]


def run_params(cfg: AppConfig) -> dict[str, Any]:
    """Configuration that determines a result, flattened for MLflow."""
    return {
        "lgbm": json.dumps(cfg.model.lgbm, sort_keys=True),
        "calibration": cfg.model.calibration_method,
        "seed": cfg.model.seed,
        "cv": json.dumps(cfg.cv.model_dump(), sort_keys=True),
        "costs": json.dumps(cfg.costs.model_dump(), sort_keys=True),
        "holdout_start": cfg.evaluation.holdout_start,
    }


def log_rows(rows: list[dict[str, Any]], cfg: AppConfig, tags: dict[str, str]) -> int:
    """Log each result row as one MLflow run. Returns the number of runs written."""
    if not cfg.tracking.enabled or not rows:
        return 0
    import mlflow  # lazy: the rest of the package works without it

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg.tracking.experiment)
    base = run_params(cfg)
    for row in rows:
        ident = {k: str(row[k]) for k in _ID_COLUMNS if k in row and row[k] is not None}
        with mlflow.start_run(run_name="/".join(ident.values())):
            mlflow.log_params({**base, **ident})
            mlflow.set_tags({**tags, **{k: str(row[k]) for k in ("feature_set_hash",) if k in row}})
            metrics = {
                k: float(v) for k, v in row.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(float(v))
            }
            mlflow.log_metrics(metrics)
    return len(rows)
