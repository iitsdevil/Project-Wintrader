"""Turning the newest closed bar into logged predictions.

Features are computed on the full stored history with the same code that built the
training matrix, so there is no train/serve skew. That costs a few seconds per asset
per bar, which is irrelevant at an hourly cadence.
"""

from __future__ import annotations

import json
import logging
from math import isfinite
from typing import Any

import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.build import build_feature_matrix
from wintrader.features.inputs import FeatureInputs, load_feature_inputs
from wintrader.features.registry import FeatureRegistry
from wintrader.holdout import holdout_access
from wintrader.ledger import inputs_hash
from wintrader.models.gbm import quantile_columns
from wintrader.monitor.live import log_prediction, prediction_dataset, read_predictions
from wintrader.regime import confidence_label, regime_labels
from wintrader.serve.availability import (
    UNAVAILABLE,
    BundleInputs,
    current_refusal,
    floor_close,
    observed_bars,
    record_refusal,
)
from wintrader.store.base import Store, stamp

log = logging.getLogger(__name__)
LIVE_PURPOSE = "live features and predictions from the newest bars (no evaluation)"
ROLES = (registry.CHAMPION, registry.PREVIOUS, registry.CANDIDATE)
NO_PREDICTION = "no prediction logged yet"


def horizon_due(horizon: str, decision_time: pd.Timestamp) -> bool:
    """True when a bar of the horizon's own timeframe closes at ``decision_time``
    (1h: every hour; 4h: 00, 04, ...; 1d: midnight UTC; 1w: Monday midnight UTC)."""
    step = timeframe_to_timedelta(horizon)
    return floor_close(decision_time, step) == decision_time


def latest_features(cfg: AppConfig, store: Store,
                    symbol: str) -> tuple[pd.DataFrame, FeatureInputs]:
    """Feature matrix up to the newest closed bar. Reads the newest data, so it is
    recorded (once a day) in the holdout audit log; nothing is evaluated."""
    x, inputs, _ = _feature_snapshot(cfg, store, symbol)
    return x, inputs


def _feature_snapshot(
    cfg: AppConfig, store: Store, symbol: str,
) -> tuple[pd.DataFrame, FeatureInputs, FeatureRegistry]:
    with holdout_access(cfg, LIVE_PURPOSE, daily=True):
        inputs = load_feature_inputs(store, cfg, symbol)
        if inputs.ohlcv.empty:
            return pd.DataFrame(index=inputs.ohlcv.index), inputs, FeatureRegistry()
        x, specs = build_feature_matrix(inputs, cfg)
    return x, inputs, specs


def forecast_time() -> pd.Timestamp:
    """Wall clock for deciding which input bar can be used now."""
    return pd.Timestamp.now(tz="UTC")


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


def predict_symbol(
    cfg: AppConfig, store: Store, symbol: str, horizons: list[str] | None = None,
    only_due: bool = True, *, refusals: dict[tuple[str, str], str] | None = None,
) -> list[dict]:
    """Issue valid forecasts from the newest actually closed bar in this cycle.

    Scheduled refusals are persisted separately; on-demand refusals are returned to
    the caller without writing a forecast. A bad bundle never stops the other roles.
    """
    now = forecast_time()
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    close = floor_close(now, base)
    horizons = horizons or cfg.production.horizons
    reason = None
    observed_close_time = None
    try:
        x, inputs, specs = _feature_snapshot(cfg, store, symbol)
    except FileNotFoundError:
        reason = f"{UNAVAILABLE}: primary price data is missing"
    else:
        if not len(x.index):
            reason = f"{UNAVAILABLE}: no closed primary price candle"
        elif (observed_close_time := x.index[-1] + base) != close:
            reason = f"{UNAVAILABLE}: newest primary candle is stale, unclosed, or off grid"
        elif not bool(observed_bars(inputs.ohlcv.iloc[[-1]]).iloc[0]):
            reason = f"{UNAVAILABLE}: latest closed primary candle is incomplete"

    def refuse(horizon: str, role: str, decision: pd.Timestamp, why: str) -> None:
        log.warning("%s %s %s: %s", symbol, horizon, role, why)
        if refusals is not None:
            refusals[horizon, role] = why
        if only_due:
            record_refusal(store, symbol, horizon, role, decision, why)

    if reason is not None:
        for horizon in horizons:
            # A stale feed can also mean a longer horizon's close was missed.
            decision = floor_close(close, timeframe_to_timedelta(horizon))
            if only_due and decision < close:
                # A failed base bar between horizon boundaries does not invalidate
                # that horizon's earlier, legitimately issued forecast.
                if observed_close_time is None or observed_close_time >= decision:
                    continue
            for role in ROLES:
                if registry.load(cfg, symbol, horizon, role) is not None:
                    refuse(horizon, role, decision, reason)
        return []

    bar_open, as_of = x.index[-1], close
    checked = BundleInputs.at_close(x, specs, inputs, as_of)
    regime = regime_labels(inputs.ohlcv["close"], cfg.regime).iloc[-1]
    out = []
    for horizon in horizons:
        if only_due and not horizon_due(horizon, as_of):
            continue
        for role in ROLES:
            bundle = registry.load(cfg, symbol, horizon, role)
            if bundle is None:
                continue
            why = checked.refusal(bundle)
            if why is not None:
                refuse(horizon, role, as_of, why)
                continue
            row = bundle.predict(checked.latest).iloc[0]
            if not all(isfinite(float(value)) for value in row):
                refuse(horizon, role, as_of, f"{UNAVAILABLE}: nonfinite model output")
                continue
            used = checked.latest[bundle.features]
            top_features = [
                {**item, "value": item["value"] if isfinite(float(item["value"])) else None}
                for item in bundle.contributions(checked.latest, cfg.production.top_features)
                if isfinite(float(item["contribution"]))
            ]
            values: dict[str, Any] = {
                **{k: float(v) for k, v in row.items()},
                "base_p_up": bundle.base_p_up, "regime": regime,
                "confidence": confidence_label(float(row["p_up"]), cfg.regime),
                "model_version": int(bundle.version or 0), "approved": bundle.approved,
                "inputs_hash": inputs_hash(used),
                "top_features": json.dumps(top_features, allow_nan=False),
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
        last = None if preds is None or preds.empty else preds.iloc[-1]
        why = current_refusal(store, symbol, horizon, role, last)
        if why is not None:
            return None, why
        if last is None:
            return None, NO_PREDICTION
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
