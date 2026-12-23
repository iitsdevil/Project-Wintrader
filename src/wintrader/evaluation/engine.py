"""Walk-forward predictions, the trading simulation and one metrics row per variant.

Every number produced here is out of sample: a test block is predicted by models fitted
and calibrated on earlier, purged rows only. Position sizing uses the model's own
volatility forecast, which is part of the same out-of-sample prediction, so nothing
about a position depends on data after its decision bar.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.backtest import (
    BacktestResult,
    funding_per_bar,
    overlap_position,
    run_backtest,
    signal_from_proba,
)
from wintrader.config import AppConfig
from wintrader.cv import window_config
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.features.indicators import ema
from wintrader.features.inputs import FeatureInputs
from wintrader.holdout import guard_development, guard_feature_inputs, holdout_start
from wintrader.models.gbm import quantile_columns
from wintrader.pipeline import checked_evaluation_series, make_dataset, walk_forward_predictions

log = logging.getLogger(__name__)
SPOT_BASELINES = ("buy_hold", "buy_hold_vol_target")  # held in spot: no funding
# Version 5 also invalidates predictions from the old bar-open holdout boundary.
_PREDICTION_CACHE_VERSION = 5


@dataclass
class Market:
    """Prices and funding the simulation runs on (development span only)."""

    close: pd.Series
    funding: pd.Series | None  # signed rate per bar; None = assumed constant rate


@dataclass
class Run:
    """Out-of-sample predictions of one asset, horizon and training window."""

    symbol: str
    horizon: str
    h: int
    window: str
    preds: pd.DataFrame
    importance: pd.DataFrame  # folds x features, gain share


def market_from_inputs(inputs: FeatureInputs, cfg: AppConfig) -> Market:
    guard_feature_inputs(inputs, cfg, "backtest market data")
    close = inputs.ohlcv["close"]
    rates = inputs.series.get("funding_rate")
    if cfg.backtest.funding == "assumed" or rates is None or rates.empty:
        return Market(close, None)
    bar = timeframe_to_timedelta(inputs.base_tf)
    return Market(close, funding_per_bar(rates["funding_rate"], close.index, bar))


def predict_symbol(inputs: FeatureInputs, cfg: AppConfig, symbol: str) -> list[Run]:
    """Train and predict every configured horizon with every training window."""
    x, y = make_dataset(inputs, cfg)  # raises if the inputs reach into the holdout
    runs = []
    for window in cfg.backtest.windows:
        wcfg = cfg.model_copy(update={"cv": window_config(cfg.cv, window)})
        for name in cfg.backtest.horizons:
            preds, importance = walk_forward_predictions(x, y, name, wcfg)
            log.info("%s %s %s: %d out-of-sample rows, %d folds", symbol, name, window,
                     len(preds), preds["fold"].nunique())
            runs.append(Run(symbol, name, cfg.targets.horizons[name], window, preds, importance))
    return runs


def _run_path(cfg: AppConfig, symbol: str, horizon: str, window: str, what: str) -> Path:
    tag = f"{symbol.replace('/', '-')}_{horizon}_{window}_{what}.parquet"
    return Path(cfg.backtest.predictions_dir) / tag


def _frame_digest(frame: pd.DataFrame) -> str:
    """Hash ordered values, timestamps and schema; ingestion time is bookkeeping only."""
    columns = sorted(c for c in frame.columns if c != "ingested_at")
    data = frame[columns]
    schema = [str(data.index.dtype), columns, list(map(str, data.dtypes))]
    digest = hashlib.sha256(json.dumps(schema).encode())
    rows = pd.util.hash_pandas_object(data, index=True)
    digest.update(rows.to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def _prediction_inputs(inputs: FeatureInputs, cfg: AppConfig) -> dict[str, str]:
    """Mirror the feeds read by enabled groups, including their availability clocks."""
    f = cfg.features
    frames = {"ohlcv": inputs.ohlcv}
    if "cross_asset" in f.groups:
        if inputs.reference is not None:
            frames["reference"] = inputs.reference
        for symbol in f.cross_asset.pair:
            if symbol in inputs.cross:
                frames[f"cross:{symbol}"] = inputs.cross[symbol]
    if "derivatives" in f.groups and inputs.perp is not None:
        frames["perp"] = inputs.perp
    for name, frame in checked_evaluation_series(inputs, cfg).items():
        frames[f"series:{name}"] = frame
    return {name: _frame_digest(frame) for name, frame in frames.items()}


def run_fingerprint(inputs: FeatureInputs, cfg: AppConfig) -> str:
    """Prediction cache identity, independent of downstream simulation settings."""
    guard_feature_inputs(inputs, cfg, "prediction cache inputs")
    parts = [p.model_dump(mode="json") for p in (cfg.features, cfg.targets, cfg.cv, cfg.model)]
    for group in ("orderflow", "news"):
        if group not in cfg.features.groups:
            parts[0].pop(group)
    if "regime" in cfg.features.groups:
        parts.append(cfg.regime.model_dump(mode="json"))
    # One metadata file covers all window/horizon files for the symbol. A partial
    # rerun must not certify leftover files from an older, larger set of runs.
    key = {
        "version": _PREDICTION_CACHE_VERSION, "base_tf": inputs.base_tf, "settings": parts,
        "windows": sorted(cfg.backtest.windows), "horizons": sorted(cfg.backtest.horizons),
        "inputs": _prediction_inputs(inputs, cfg),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _meta_path(cfg: AppConfig, symbol: str) -> Path:
    return Path(cfg.backtest.predictions_dir) / f"{symbol.replace('/', '-')}_meta.json"


def save_runs(runs: list[Run], cfg: AppConfig, fingerprint: str) -> None:
    for r in runs:
        path = _run_path(cfg, r.symbol, r.horizon, r.window, "preds")
        path.parent.mkdir(parents=True, exist_ok=True)
        r.preds.to_parquet(path)
        imp = r.importance.copy()
        imp.index = imp.index.astype(str)
        imp.to_parquet(_run_path(cfg, r.symbol, r.horizon, r.window, "importance"))
    for symbol in {r.symbol for r in runs}:
        _meta_path(cfg, symbol).write_text(json.dumps({
            "fingerprint": fingerprint, "version": _PREDICTION_CACHE_VERSION,
            "cutoff": holdout_start(cfg).isoformat(),
        }), encoding="utf-8")


def current_cache_metadata(cfg: AppConfig, symbol: str) -> dict | None:
    path = _meta_path(cfg, symbol)
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict) or meta.get("version") != _PREDICTION_CACHE_VERSION:
        return None
    return meta if meta.get("cutoff") == holdout_start(cfg).isoformat() else None


def guard_cached_rows(cfg: AppConfig, frame: pd.DataFrame, horizon: str) -> None:
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    times = pd.DatetimeIndex(frame.index)
    guard_development(times + base, cfg, "cached predictions")
    columns = [c for c in ("y_ret", "y_up", "y_vol") if c in frame]
    if columns:
        observed = frame[columns].notna().any(axis=1)
        guard_development(times[observed] + (cfg.targets.horizons[horizon] + 1) * base,
                          cfg, "cached outcomes")


def load_runs(cfg: AppConfig, symbol: str, fingerprint: str) -> list[Run] | None:
    """Cached predictions of an earlier run, or None if any are missing or were
    computed from different data or settings."""
    meta = current_cache_metadata(cfg, symbol)
    if meta is None or meta.get("fingerprint") != fingerprint:
        return None
    runs = []
    for window in cfg.backtest.windows:
        for name in cfg.backtest.horizons:
            path = _run_path(cfg, symbol, name, window, "preds")
            if not path.exists():
                return None
            preds = pd.read_parquet(path)
            guard_cached_rows(cfg, preds, name)
            imp = pd.read_parquet(_run_path(cfg, symbol, name, window, "importance"))
            runs.append(Run(symbol, name, cfg.targets.horizons[name], window, preds, imp))
    return runs


# --------------------------------------------------------------------------- positions


def vol_scale(vol_h: pd.Series, h: int, cfg: AppConfig) -> pd.Series:
    """Position size that targets a constant annualised volatility. ``vol_h`` is a
    volatility over the next ``h`` bars known at the decision bar (a forecast or a
    trailing estimate)."""
    annual = vol_h / np.sqrt(h) * np.sqrt(cfg.evaluation.bars_per_year)
    size = cfg.backtest.sizing.target_vol / annual.clip(lower=1e-9)
    return size.clip(upper=cfg.backtest.sizing.max_leverage).fillna(0.0)


def model_position(preds: pd.DataFrame, h: int, band: float, sizing: str,
                   cfg: AppConfig) -> pd.Series:
    """Signal from the P(up) threshold, sized, then held for ``h`` bars as ``h``
    overlapping sub-positions of 1/h each."""
    signal = signal_from_proba(preds["p_up"], band, cfg.strategy.allow_short)
    if sizing == "vol_target":
        signal = signal * vol_scale(preds["vol"], h, cfg)
    elif sizing != "unit":
        raise ValueError(f"unknown sizing: {sizing!r}")
    return overlap_position(signal, h)


def naive_vol(close: pd.Series, h: int, cfg: AppConfig) -> pd.Series:
    """Trailing realised volatility scaled to the horizon (the naive vol forecast)."""
    w = max(h, cfg.evaluation.naive_vol_min_window)
    return np.sqrt((np.log(close).diff() ** 2).rolling(w).mean() * h)


def baseline_positions(index: pd.DatetimeIndex, close: pd.Series, h: int,
                       cfg: AppConfig) -> dict[str, pd.Series]:
    """Naive strategies on exactly the bars the model trades. All use trailing data."""
    s = cfg.strategy
    short = -1.0 if s.allow_short else 0.0
    ma_up = (ema(close, s.ma_fast) > ema(close, s.ma_slow)).reindex(index)
    last_ret = np.log(close).diff().reindex(index)
    rng = np.random.default_rng(cfg.model.seed)
    one = pd.Series(1.0, index=index)
    return {
        "buy_hold": one,
        "buy_hold_vol_target": vol_scale(naive_vol(close, h, cfg).reindex(index), h, cfg),
        "ma_cross": overlap_position(pd.Series(np.where(ma_up, 1.0, short), index=index), h),
        "reversal": overlap_position(
            pd.Series(np.where(last_ret < 0, 1.0, short), index=index), h),
        "random": overlap_position(
            pd.Series(rng.choice([1.0, short], size=len(index)), index=index), h),
    }


def simulate(position: pd.Series, market: Market, cfg: AppConfig, fee_bps: float | None = None,
             charge_funding: bool = True) -> BacktestResult:
    """After-cost simulation with the configured latency. A spot market never pays
    funding: that cost exists only for perpetual futures."""
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    guard_development(pd.DatetimeIndex(position.index) + base, cfg, "simulation positions")
    guard_development(pd.DatetimeIndex(market.close.index) + base, cfg, "simulation prices")
    if market.funding is not None:
        guard_development(pd.DatetimeIndex(market.funding.index) + base, cfg, "simulation funding")
    costs = cfg.costs if fee_bps is None else cfg.costs.model_copy(
        update={"taker_fee_bps": fee_bps})
    funding = charge_funding and cfg.costs.market == "perp"
    return run_backtest(position, market.close, costs, cfg.evaluation.bars_per_year,
                        cfg.backtest.latency_bars, market.funding, funding)


def simulate_baselines(index: pd.DatetimeIndex, market: Market, h: int,
                       cfg: AppConfig) -> dict[str, BacktestResult]:
    return {
        name: simulate(pos, market, cfg, charge_funding=name not in SPOT_BASELINES)
        for name, pos in baseline_positions(index, market.close, h, cfg).items()
    }


# ----------------------------------------------------------------------------- metrics


def strategy_row(res: BacktestResult) -> dict[str, float]:
    """Strategy metrics plus the per-bar moments the Deflated Sharpe Ratio needs."""
    net, sd = res.net, res.net.std()
    keep = ("total_return", "cagr", "sharpe", "sharpe_gross", "sortino", "calmar",
            "max_drawdown", "win_rate", "profit_factor", "n_trades", "turnover_per_year",
            "exposure", "avg_abs_position")
    return {
        **{k: res.stats[k] for k in keep},
        "sr_bar": float(net.mean() / sd) if sd > 0 else 0.0,
        "skew": float(net.skew()) if sd > 0 else 0.0,
        "kurt": float(net.kurt() + 3) if sd > 0 else 3.0,
        "n_bars": len(net),
    }


def forecast_row(run: Run, close: pd.Series, cfg: AppConfig) -> dict[str, Any]:
    """Forecast quality of one run against its naive counterparts, and whether it beats
    them. Baselines: training-fold base rate (direction), unconditional training
    quantiles (pinball), zero / random walk (point return), trailing volatility."""
    qs, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    if run.h != cfg.targets.horizons[run.horizon]:
        raise ValueError("forecast horizon does not match configured duration")
    guard_cached_rows(cfg, run.preds, run.horizon)
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    guard_development(pd.DatetimeIndex(close.index) + base, cfg, "forecast evaluation prices")
    h = run.h
    ev = run.preds.dropna(subset=["y_ret"])
    yu, yr, yv = (ev[c].to_numpy() for c in ("y_up", "y_ret", "y_vol"))
    p, prior = ev["p_up"].to_numpy(), ev["base_p_up"].to_numpy()
    log_c = np.log(close)
    persistence = (log_c.diff(h) > 0).astype(float).reindex(ev.index).to_numpy()
    reversal = (log_c.diff() < 0).astype(float).reindex(ev.index).to_numpy()
    nv = naive_vol(close, h, cfg).reindex(ev.index).to_numpy()
    mid = ev[qcols[len(qcols) // 2]].to_numpy()
    zero = np.zeros_like(yr)
    naive_acc = {
        "acc_prior": M.accuracy(yu, prior + 1e-9),
        "acc_persistence": M.accuracy(yu, persistence),
        "acc_reversal": M.accuracy(yu, reversal),
    }
    nominal = qs[-1] - qs[0]
    row: dict[str, Any] = {
        "symbol": run.symbol, "horizon": run.horizon, "window": run.window,
        "n_oos": len(ev), "n_effective": round(len(ev) / h, 1),
        "folds": int(ev["fold"].nunique()),
        "acc": M.accuracy(yu, p), "acc_se": float(np.sqrt(0.25 / (len(ev) / h))),
        **naive_acc,
        "balanced_acc": M.balanced_accuracy(yu, p), "f1": M.f1(yu, p), "auc": M.auc(yu, p),
        "brier": M.brier(yu, p), "brier_prior": M.brier(yu, prior),
        "log_loss": M.log_loss(yu, p), "log_loss_prior": M.log_loss(yu, prior),
        "ece": M.expected_calibration_error(yu, p, cfg.modeling.reliability_bins),
        "pinball": float(np.mean(
            [M.pinball(yr, ev[c].to_numpy(), q) for q, c in zip(qs, qcols, strict=True)])),
        "pinball_base": float(np.mean(
            [M.pinball(yr, ev[f"base_{c}"].to_numpy(), q)
             for q, c in zip(qs, qcols, strict=True)])),
        "coverage": M.coverage(yr, ev[qcols[0]].to_numpy(), ev[qcols[-1]].to_numpy()),
        "coverage_nominal": nominal,
        "ret_mae": M.mae(yr, mid), "ret_mae_zero": M.mae(yr, zero),
        "ret_rmse": M.rmse(yr, mid), "ret_rmse_zero": M.rmse(yr, zero),
        "vol_qlike": M.qlike(yv, ev["vol"].to_numpy()), "vol_qlike_naive": M.qlike(yv, nv),
        "vol_mae": M.mae(yv, ev["vol"].to_numpy()), "vol_mae_naive": M.mae(yv, nv),
        "vol_rmse": M.rmse(yv, ev["vol"].to_numpy()), "vol_rmse_naive": M.rmse(yv, nv),
    }
    row["direction_beats_baselines"] = bool(
        row["brier"] < row["brier_prior"] and row["acc"] > max(naive_acc.values()))
    row["quantiles_beat_baseline"] = bool(row["pinball"] < row["pinball_base"])
    row["coverage_ok"] = bool(abs(row["coverage"] - nominal) <= 0.05)
    row["point_beats_random_walk"] = bool(
        row["ret_mae"] < row["ret_mae_zero"] and row["ret_rmse"] < row["ret_rmse_zero"])
    row["vol_beats_naive"] = bool(
        row["vol_qlike"] < row["vol_qlike_naive"] and row["vol_rmse"] < row["vol_rmse_naive"])
    threshold = cfg.evaluation.leakage_accuracy_threshold.get(run.horizon, 0.60)
    row["suspected_leakage"] = bool(row["acc"] > threshold)
    return row


def reliability(preds: pd.DataFrame, bins: int) -> pd.DataFrame:
    """Mean predicted P(up) against the observed share of up bars, in equal-count bins."""
    ev = preds.dropna(subset=["y_ret"]).sort_values("p_up")
    chunks = np.array_split(np.arange(len(ev)), bins)
    return pd.DataFrame([
        {"predicted": float(ev["p_up"].iloc[c].mean()),
         "observed": float(ev["y_up"].iloc[c].mean()), "n": len(c)}
        for c in chunks if len(c)
    ])
