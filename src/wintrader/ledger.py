"""The live forecast ledger: what was forecast, and what then happened.

Two write-once datasets per asset, horizon and model role:

``predictions/...``  one row per forecast, written the moment it is issued: decision
                     time, model version, a hash of the exact inputs, P(up), quantiles
                     and the volatility forecast (see ``monitor.live.log_prediction``)
``outcomes/...``     one row per forecast whose horizon has fully passed: realised
                     return, direction and volatility, the two prices, and the naive
                     volatility forecast as it stood at issue time

A forecast row is never touched again: the outcome goes into its own dataset, keyed by
the same bar. Both use the store's first-write-wins rule, so neither can be edited or
re-scored later. Forecasts that were never made are in ``missed/...`` (see
``serve.service.log_missed``), not here.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv, timeframe_to_timedelta
from wintrader.evaluation.engine import naive_vol
from wintrader.holdout import holdout_access
from wintrader.monitor.live import read_predictions, resolve
from wintrader.store.base import Store, dataset_id, stamp

ROLES = (registry.CHAMPION, registry.PREVIOUS, registry.CANDIDATE)
OUTCOME_PURPOSE = "recording outcomes of live forecasts (no model evaluation or selection)"
OUTCOME_COLUMNS = ["y_ret", "y_up", "y_vol", "close_at_issue", "close_at_target", "naive_vol"]


def inputs_hash(row: pd.DataFrame) -> str:
    """Fingerprint of the exact feature values a forecast was made from: the feature
    names in order and their float64 bytes (NaN included)."""
    digest = hashlib.sha256("|".join(map(str, row.columns)).encode())
    digest.update(np.ascontiguousarray(row.to_numpy(dtype="float64")).tobytes())
    return digest.hexdigest()[:16]


def outcome_dataset(symbol: str, horizon: str, role: str) -> str:
    return dataset_id("outcomes", role, horizon, symbol)


def record_outcomes(cfg: AppConfig, store: Store, symbol: str, close: pd.Series) -> int:
    """Write the outcome of every live forecast whose horizon has passed and that has
    none yet. Returns how many were written. Existing outcome rows are never changed."""
    bar = timeframe_to_timedelta(cfg.data.base_timeframe)
    written = 0
    for horizon in cfg.production.horizons:
        h = cfg.targets.horizons[horizon]
        for role in ROLES:
            preds = read_predictions(store, symbol, horizon, role)
            if preds is None or preds.empty:
                continue
            done = resolve(preds, close, h, cfg)
            if done.empty:
                continue
            frame = pd.DataFrame({
                "y_ret": done["y_ret"], "y_up": done["y_up"], "y_vol": done["y_vol"],
                "close_at_issue": close.reindex(done.index),
                "close_at_target": close.shift(-h).reindex(done.index),
                # trailing volatility as it stood at the forecast bar: the naive forecast
                "naive_vol": naive_vol(close, h, cfg).reindex(done.index),
            })
            # known when the last bar of the horizon closes
            known = pd.DatetimeIndex(done.index) + (h + 1) * bar
            written += store.upsert(outcome_dataset(symbol, horizon, role),
                                    stamp(frame, known, role))
    return written


def record_all(cfg: AppConfig, store: Store) -> int:
    """Outcomes for every configured asset. Reads the newest prices, which is noted in
    the holdout audit log once a day; nothing is evaluated or selected here."""
    total = 0
    with holdout_access(cfg, OUTCOME_PURPOSE, daily=True):
        for symbol in cfg.data.symbols:
            try:
                bars = load_ohlcv(store, cfg.data.exchange, symbol, cfg.data.base_timeframe)
            except FileNotFoundError:
                continue
            total += record_outcomes(cfg, store, symbol, bars["close"])
    return total


def read_ledger(store: Store, symbol: str, horizon: str,
                role: str = registry.CHAMPION) -> pd.DataFrame | None:
    """Forecasts with their recorded outcome (NaN while the horizon is still open)."""
    preds = read_predictions(store, symbol, horizon, role)
    if preds is None:
        return None
    try:
        outcomes = store.read(outcome_dataset(symbol, horizon, role))[OUTCOME_COLUMNS]
    except FileNotFoundError:
        outcomes = pd.DataFrame(columns=OUTCOME_COLUMNS, index=preds.index[:0], dtype=float)
    return preds.join(outcomes)


def resolved(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger[ledger["y_ret"].notna()]
