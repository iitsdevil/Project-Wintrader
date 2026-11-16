"""Turning the newest closed bar into logged predictions.

Features are computed on the full stored history with the same code that built the
training matrix, so there is no train/serve skew. That costs a few seconds per asset
per bar, which is irrelevant at an hourly cadence.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.build import build_feature_matrix
from wintrader.features.inputs import FeatureInputs, load_feature_inputs
from wintrader.holdout import holdout_access
from wintrader.ledger import inputs_hash
from wintrader.models.gbm import quantile_columns
from wintrader.monitor.live import log_prediction, prediction_dataset, read_predictions
from wintrader.regime import confidence_label, regime_labels
from wintrader.store.base import Store, stamp

log = logging.getLogger(__name__)
LIVE_PURPOSE = "live features and predictions from the newest bars (no evaluation)"
ROLES = (registry.CHAMPION, registry.PREVIOUS, registry.CANDIDATE)
_WEEK_ANCHOR = pd.Timestamp("1970-01-05", tz="UTC")  # a Monday, like the weekly bars


def horizon_due(horizon: str, decision_time: pd.Timestamp) -> bool:
    """True when a bar of the horizon's own timeframe closes at ``decision_time``
    (1h: every hour; 4h: 00, 04, ...; 1d: midnight UTC; 1w: Monday midnight UTC)."""
    step = timeframe_to_timedelta(horizon)
    return (decision_time - _WEEK_ANCHOR) % step == pd.Timedelta(0)


def latest_features(cfg: AppConfig, store: Store,
                    symbol: str) -> tuple[pd.DataFrame, FeatureInputs]:
    """Feature matrix up to the newest closed bar. Reads the newest data, so it is
    recorded (once a day) in the holdout audit log; nothing is evaluated."""
    with holdout_access(cfg, LIVE_PURPOSE, daily=True):
        inputs = load_feature_inputs(store, cfg, symbol)
        x, _ = build_feature_matrix(inputs, cfg)
    return x, inputs


def missed_bars(last_logged: pd.Timestamp, bar_open: pd.Timestamp, horizon: str,
                base_tf: str) -> pd.DatetimeIndex:
    """Open times of the bars between the last logged forecast and the current bar at
    whose close a ``horizon`` forecast was due but never made."""
    base = timeframe_to_timedelta(base_tf)
    between = pd.date_range(last_logged + base, bar_open - base, freq=base)
    return pd.DatetimeIndex([t for t in between if horizon_due(horizon, t + base)])


def log_missed(store: Store, symbol: str, horizon: str, role: str, bar_open: pd.Timestamp,
               base_tf: str) -> int:
    """Record the forecasts that were never made since this role's last logged one (the
    system was down). They are written to a separate ``missed`` dataset and are NEVER
    filled in afterwards: a forecast made late would not be a live forecast."""
    from wintrader.ops import missed_dataset

    last = store.last_event_time(prediction_dataset(symbol, horizon, role))
    if last is None or last >= bar_open:
        return 0
    gaps = missed_bars(last, bar_open, horizon, base_tf)
    if not len(gaps):
        return 0
    frame = pd.DataFrame({"reason": "no forecast was made at this bar close"}, index=gaps)
    base = timeframe_to_timedelta(base_tf)
    return store.upsert(missed_dataset(symbol, horizon, role), stamp(frame, gaps + base, role))


def predict_symbol(cfg: AppConfig, store: Store, symbol: str,
                   horizons: list[str] | None = None, only_due: bool = True) -> list[dict]:
    """Predict from the newest closed bar with every model role that exists and log
    each forecast. ``only_due`` restricts to horizons whose own bar just closed.

    Only the newest bar is ever predicted. Bars that passed while the system was down
    are logged as missed, not forecast after the fact."""
    x, inputs = latest_features(cfg, store, symbol)
    bar_open = x.index[-1]
    as_of = bar_open + timeframe_to_timedelta(inputs.base_tf)
    regime = regime_labels(inputs.ohlcv["close"], cfg.regime).iloc[-1]
    out = []
    for horizon in horizons or cfg.production.horizons:
        if only_due and not horizon_due(horizon, as_of):
            continue
        for role in ROLES:
            bundle = registry.load(cfg, symbol, horizon, role)
            if bundle is None:
                continue
            row = bundle.predict(x.iloc[[-1]]).iloc[0]
            used = x[bundle.features].iloc[[-1]]
            values: dict[str, Any] = {
                **{k: float(v) for k, v in row.items()},
                "base_p_up": bundle.base_p_up, "regime": regime,
                "confidence": confidence_label(float(row["p_up"]), cfg.regime),
                "model_version": int(bundle.version or 0), "approved": bundle.approved,
                "inputs_hash": inputs_hash(used),
                "top_features": json.dumps(
                    bundle.contributions(x, cfg.production.top_features)),
            }
            missed = log_missed(store, symbol, horizon, role, bar_open, inputs.base_tf)
            if missed:
                log.warning("%s %s %s: %d forecast bar(s) missed while not running", symbol,
                            horizon, role, missed)
            new = log_prediction(store, symbol, horizon, role, bar_open, as_of, values)
            out.append({"symbol": symbol, "horizon": horizon, "role": role,
                        "as_of": as_of.isoformat(), "logged": new, "missed": missed, **values})
    return out


def latest_prediction(cfg: AppConfig, store: Store, symbol: str,
                      horizon: str) -> tuple[dict[str, Any] | None, str]:
    """Newest logged forecast to serve, and why if there is none.

    The champion is served. Without a champion the candidate (a model that failed the
    gates) is served only when ``serving.serve_unapproved`` is on."""
    roles = [registry.CHAMPION] + ([registry.CANDIDATE] if cfg.serving.serve_unapproved else [])
    versions = registry.alias_versions(cfg, symbol, horizon)
    for role in roles:
        if versions[role] is None:
            continue
        preds = read_predictions(store, symbol, horizon, role)
        if preds is None or preds.empty:
            return None, "no prediction logged yet"
        last = preds.iloc[-1]
        qcols = quantile_columns(cfg.targets.quantiles)
        tags = registry.version_tags(cfg, symbol, horizon, int(last["model_version"]))
        return {
            "symbol": symbol, "horizon": horizon,
            "as_of": last["available_time"].isoformat(),
            "p_up": float(last["p_up"]),
            "quantiles": {c: float(last[c]) for c in qcols},
            "vol": float(last["vol"]),
            "regime": str(last["regime"]), "confidence": str(last["confidence"]),
            "top_features": json.loads(last["top_features"]),
            "model": {
                "name": registry.model_name(cfg, symbol, horizon),
                "version": int(last["model_version"]), "role": role,
                "approved": bool(last["approved"]),
                "gate_failures": json.loads(tags.get("gate_failures", "[]")),
                "trading_edge": tags.get("trading_gates_passed") == "True",
                "trading_failures": json.loads(tags.get("trading_failures", "[]")),
                "feature_set_hash": tags.get("feature_set_hash"),
                "trained_at": tags.get("trained_at"),
            },
        }, ""
    if versions[registry.CANDIDATE] is not None:
        return None, "no approved model: the newest model failed the forecast-quality gates"
    return None, "no model registered"
