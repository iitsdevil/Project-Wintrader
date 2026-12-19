"""Retraining: validate, apply the gates, fit the production model, register, promote.

There are two sets of gates. The FORECAST gates (calibration, beating the base rate,
quantile coverage, no leakage flag) decide promotion: a model that passes them is
served as a probabilistic forecast. The TRADING gates (beating the baselines after
costs, Deflated Sharpe) decide nothing about serving; a model that fails them is
labelled as having no demonstrated trading edge.

Two different data sets are involved and must not be confused:

* VALIDATION is a purged walk-forward, by default on development data only (before the
  final-test holdout). Its numbers decide whether a model may be promoted.
* The PRODUCTION FIT uses every labelled row up to now. It is logged in the holdout
  audit file (the newest rows lie inside the holdout window) and produces no
  performance number, so it cannot be used to select anything.

While the holdout is locked the development data is frozen, so the validation verdict
of a given configuration does not change from one retraining to the next. What changes
is the fitted model; whether the new fit is better is judged live (see monitor.run).
"""

from __future__ import annotations

import logging
import math
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader.config import AppConfig, GateConfig
from wintrader.cv import final_split, window_config
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.evaluation import robustness as R
from wintrader.evaluation.engine import (
    Run,
    forecast_row,
    load_runs,
    market_from_inputs,
    model_position,
    run_fingerprint,
    simulate,
    simulate_baselines,
    strategy_row,
)
from wintrader.features.build import build_feature_matrix
from wintrader.features.inputs import FeatureInputs, load_feature_inputs
from wintrader.holdout import development_inputs, holdout_access, holdout_start
from wintrader.models.gbm import HorizonModel
from wintrader.monitor.drift import build_reference
from wintrader.pipeline import make_dataset, observed_fit_rows, walk_forward_predictions
from wintrader.registry import ModelBundle, register, set_role
from wintrader.research.common import load_trials
from wintrader.store.base import Store
from wintrader.targets import build_targets, horizon_targets
from wintrader.tracking import data_version, feature_set_hash

log = logging.getLogger(__name__)
FIT_PURPOSE = "production model fit on all data (no evaluation)"


def _prior_sharpes(cfg: AppConfig) -> pd.Series:
    """Per-bar Sharpe of every strategy variant tried so far (research + backtest)."""
    parts = [load_trials(cfg)["sr_bar"]]
    path = Path(cfg.research.results_dir) / "backtest_strategies.csv"
    if path.exists():
        parts.append(pd.read_csv(path)["sr_bar"])
    return pd.concat(parts, ignore_index=True).dropna()


def validate_symbol(inputs: FeatureInputs, cfg: AppConfig, symbol: str) -> dict[str, dict]:
    """Walk-forward validation of the primary configuration for every production
    horizon. ``inputs`` must be development inputs unless the holdout is open."""
    p = cfg.backtest.primary
    cached = load_runs(cfg, symbol, run_fingerprint(inputs, cfg))
    if cached is not None:
        runs = [r for r in cached if r.window == p.window and r.horizon in cfg.production.horizons]
        log.info("%s: validation from cached walk-forward predictions", symbol)
    else:
        x, y = make_dataset(inputs, cfg)
        wcfg = cfg.model_copy(update={"cv": window_config(cfg.cv, p.window)})
        runs = []
        for name in cfg.production.horizons:
            preds, imp = walk_forward_predictions(x, y, name, wcfg)
            runs.append(Run(symbol, name, cfg.targets.horizons[name], p.window, preds, imp))
    market = market_from_inputs(inputs, cfg)
    prior = _prior_sharpes(cfg)
    out = {}
    for run in runs:
        ident = {"symbol": symbol, "horizon": run.horizon}
        res = simulate(model_position(run.preds, run.h, p.entry_band, p.sizing, cfg), market, cfg)
        model = pd.DataFrame([{**ident, "variant": "primary", **strategy_row(res)}])
        base = pd.DataFrame([
            {**ident, "variant": k, **strategy_row(v)}
            for k, v in simulate_baselines(run.preds.index, market, run.h, cfg).items()])
        strat = R.deflate(R.flag_against_baselines(model, base), prior).iloc[0]
        keep = ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "sharpe_buy_hold",
                "best_baseline_sharpe", "beats_buy_hold", "beats_all_baselines", "dsr", "n_trials")
        out[run.horizon] = {
            **{k: v for k, v in forecast_row(run, market.close, cfg).items()
               if k not in ("symbol", "horizon", "window")},
            **{f"strategy_{k}" if k in ("total_return", "cagr", "sharpe", "sortino",
                                        "max_drawdown") else k:
               (v.item() if hasattr(v, "item") else v) for k, v in strat[list(keep)].items()},
        }
    return out


def _invalid_gate_metrics(
    v: dict[str, Any], numbers: list[str], flags: list[str],
) -> list[str]:
    """Missing or malformed evidence must not appear to pass a gate."""
    invalid = []
    for key in numbers:
        value = v.get(key)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            invalid.append(key)
    invalid.extend(key for key in flags if not isinstance(v.get(key), (bool, np.bool_)))
    return invalid


def check_gates(v: dict[str, Any], gates: GateConfig) -> tuple[list[str], list[str]]:
    """Every gate the validation fails, in plain words, as (forecast, trading).

    An empty forecast list means the model may be promoted and served as a forecast.
    An empty trading list on top of that means it may also claim a trading edge."""
    g, t = gates.forecast, gates.trading
    fails: list[str] = []
    trading: list[str] = []
    forecast_numbers = ["n_effective", "brier", "brier_prior", "pinball", "pinball_base",
                        "coverage", "coverage_nominal", "ece", "acc"]
    forecast_flags = []
    if g.forbid_leakage_flag:
        forecast_flags.append("suspected_leakage")
    if g.require_vol_beats_naive:
        forecast_flags.append("vol_beats_naive")
    invalid = _invalid_gate_metrics(v, forecast_numbers, forecast_flags)
    if invalid:
        fails.append("missing or invalid forecast metrics: " + ", ".join(invalid))
    else:
        if v["n_effective"] < g.min_effective_samples:
            fails.append(f"only {v['n_effective']:.0f} effective out-of-sample samples "
                         f"(need {g.min_effective_samples:.0f})")
        excess = v["brier"] - v["brier_prior"]
        if excess > g.max_brier_excess:
            fails.append(f"Brier {v['brier']:.4f} is not better than the base rate "
                         f"{v['brier_prior']:.4f}")
        base = v["pinball_base"]
        if base <= 0:
            fails.append("quantile pinball baseline must be positive to compare relative loss")
        else:
            pin = (v["pinball"] - base) / base
            if pin > g.max_pinball_excess:
                fails.append(f"quantile pinball loss is {pin:+.1%} vs unconditional quantiles")
        if abs(v["coverage"] - v["coverage_nominal"]) > g.coverage_tolerance:
            fails.append(f"q10-q90 coverage {v['coverage']:.1%} is outside "
                         f"{v['coverage_nominal']:.0%} +/- {g.coverage_tolerance:.0%}")
        if v["ece"] > g.max_ece:
            fails.append(f"calibration error {v['ece']:.3f} above {g.max_ece}")
        if g.forbid_leakage_flag and v["suspected_leakage"]:
            fails.append(f"accuracy {v['acc']:.1%} is implausibly high: suspected leakage")
        if g.require_vol_beats_naive and not v["vol_beats_naive"]:
            fails.append("volatility forecast does not beat trailing volatility")

    trading_numbers = ["dsr", "n_trials"]
    trading_flags = []
    if t.require_beats_buy_hold:
        trading_numbers += ["strategy_sharpe", "strategy_total_return"]
        trading_flags.append("beats_buy_hold")
    if t.require_beats_all_baselines:
        trading_numbers.append("best_baseline_sharpe")
        trading_flags.append("beats_all_baselines")
    invalid = _invalid_gate_metrics(v, trading_numbers, trading_flags)
    if invalid:
        trading.append("missing or invalid trading metrics: " + ", ".join(invalid))
    else:
        if t.require_beats_buy_hold and not v["beats_buy_hold"]:
            trading.append(f"strategy Sharpe {v['strategy_sharpe']:.2f} / return "
                           f"{v['strategy_total_return']:+.1%} "
                           "does not beat buy-and-hold after costs")
        if t.require_beats_all_baselines and not v["beats_all_baselines"]:
            trading.append(f"strategy does not beat every naive baseline after costs "
                           f"(best baseline Sharpe {v['best_baseline_sharpe']:.2f})")
        if v["dsr"] < t.min_dsr:
            trading.append(f"Deflated Sharpe Ratio {v['dsr']:.2f} below {t.min_dsr} "
                           f"({int(v['n_trials'])} trials)")
    return fails, trading


def fit_bundle(x: pd.DataFrame, y_all: pd.DataFrame, inputs: FeatureInputs, cfg: AppConfig,
               symbol: str, horizon: str, validation: dict[str, Any]) -> ModelBundle:
    """Fit on every row whose label is already known. Nothing is evaluated here."""
    h = cfg.targets.horizons[horizon]
    y = horizon_targets(y_all, horizon)
    fit, calib = final_split(len(x), h, cfg.cv)
    fit, calib = observed_fit_rows(y, fit, calib)
    model = HorizonModel(cfg.model, cfg.targets.quantiles).fit(
        x.iloc[fit], y.iloc[fit], x.iloc[calib], y.iloc[calib])
    train = np.concatenate([fit, calib])
    recent = x.iloc[train[-cfg.production.reference_rows:]]
    p_calib = model.direction.predict(x.iloc[calib])
    bar = timeframe_to_timedelta(inputs.base_tf)
    gate_failures, trading_failures = check_gates(validation, cfg.production.gates)
    return ModelBundle(
        symbol=symbol, horizon=horizon, h=h, model=model, features=list(x.columns),
        feature_set_hash=feature_set_hash(x.columns), data_version=data_version(inputs.ohlcv),
        trained_at=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        train_end=(x.index[train[-1]] + bar).isoformat(),
        base_p_up=float(y["up"].iloc[train].mean()),
        reference=build_reference(recent, p_calib, cfg.monitoring.psi_bins,
                                  cfg.production.reference_sample, cfg.model.seed,
                                  cfg.monitoring.window_bars),
        validation=validation, gate_failures=gate_failures,
        trading_failures=trading_failures,
    )


def retrain_symbol(cfg: AppConfig, store: Store, symbol: str,
                   horizons: list[str] | None = None) -> list[dict[str, Any]]:
    """Validate, fit, register and (if the gates pass) promote one asset's models."""
    if cfg.production.validation_data == "development":
        bounded = load_feature_inputs(store, cfg, symbol, available_before=holdout_start(cfg))
        validation = validate_symbol(development_inputs(bounded, cfg), cfg, symbol)
        full = None
    else:
        with holdout_access(cfg, f"retraining validation on ALL data incl. holdout: {symbol}"):
            full = load_feature_inputs(store, cfg, symbol)
            validation = validate_symbol(full, cfg, symbol)
    results = []
    with holdout_access(cfg, FIT_PURPOSE, daily=True):
        if full is None:
            full = load_feature_inputs(store, cfg, symbol)
        x, _ = build_feature_matrix(full, cfg)
        y = build_targets(full.ohlcv, cfg.targets)
        w = cfg.cv.warmup_bars
        x, y = x.iloc[w:], y.iloc[w:]
        for horizon in horizons or cfg.production.horizons:
            bundle = fit_bundle(x, y, full, cfg, symbol, horizon, validation[horizon])
            version = register(cfg, bundle)
            role = set_role(cfg, symbol, horizon, version, bundle.approved)
            log.info("%s %s: version %d -> %s (%d forecast gates failed, %d trading gates "
                     "failed)", symbol, horizon, version, role, len(bundle.gate_failures),
                     len(bundle.trading_failures or []))
            results.append({"symbol": symbol, "horizon": horizon, "version": version,
                            "role": role, "approved": bundle.approved,
                            "trading_edge": bundle.trading_edge,
                            "gate_failures": bundle.gate_failures,
                            "trading_failures": bundle.trading_failures})
    return results


def retrain(cfg: AppConfig, store: Store, symbols: list[str] | None = None,
            horizons: list[str] | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for symbol in symbols or cfg.data.symbols:
        results += retrain_symbol(cfg, store, symbol, horizons)
    return results
