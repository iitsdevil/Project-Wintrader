"""Evaluation and backtesting engine (``wintrader backtest``). Development data only.

``run`` trains (or reloads) the walk-forward predictions, simulates every strategy
variant and baseline after costs, runs the robustness checks, writes the result tables
to ``results/backtest_*.csv`` and the HTML report."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from wintrader.backtest import BacktestResult
from wintrader.config import AppConfig
from wintrader.evaluation import robustness as R
from wintrader.evaluation.engine import (
    Market,
    Run,
    forecast_row,
    load_runs,
    market_from_inputs,
    model_position,
    predict_symbol,
    reliability,
    run_fingerprint,
    save_runs,
    simulate,
    simulate_baselines,
    strategy_row,
)
from wintrader.evaluation.report import Detail, ReportData, render
from wintrader.features.inputs import FeatureInputs
from wintrader.research.common import load_trials, save
from wintrader.tracking import data_version, log_rows

log = logging.getLogger(__name__)
__all__ = ["evaluate_runs", "run"]


def _importance(run: Run, top: int) -> pd.DataFrame:
    """Mean gain share over folds and how often a feature is in a fold's top ``top``."""
    imp = run.importance
    in_top = imp.rank(axis=1, ascending=False) <= top
    out = pd.DataFrame({"gain_share": imp.mean(), "top_share": in_top.mean()})
    out = out.sort_values("gain_share", ascending=False).head(top)
    return out.rename_axis("feature").reset_index()


def _variant(window: str, sizing: str, band: float) -> str:
    return f"{window}/{sizing}/band={band:g}"


def evaluate_runs(runs: list[Run], market: Market, cfg: AppConfig) -> dict[str, Any]:
    """All tables for one asset: forecast rows, model and baseline strategy rows, and
    the per-horizon detail of the primary configuration."""
    bt, p, bpy = cfg.backtest, cfg.backtest.primary, cfg.evaluation.bars_per_year
    regime = R.market_regime(market.close, bt.market_regime)
    out: dict[str, Any] = {k: [] for k in (
        "forecast", "models", "baselines", "by_year", "by_regime", "monte_carlo",
        "sensitivity", "importance", "details")}
    for run in runs:
        ident = {"symbol": run.symbol, "horizon": run.horizon}
        out["forecast"].append(forecast_row(run, market.close, cfg))
        results: dict[tuple[str, float], BacktestResult] = {}
        for sizing in bt.sizings:
            for band in bt.entry_bands:
                res = simulate(model_position(run.preds, run.h, band, sizing, cfg), market, cfg)
                results[sizing, band] = res
                out["models"].append({
                    "step": "backtest", "variant": _variant(run.window, sizing, band), **ident,
                    "window": run.window, "sizing": sizing, "entry_band": band,
                    "primary": (run.window, sizing, band) == (p.window, p.sizing, p.entry_band),
                    **strategy_row(res),
                })
        if run.window != p.window:
            continue
        base = simulate_baselines(run.preds.index, market, run.h, cfg)
        out["baselines"] += [{"step": "backtest", "variant": name, **ident, **strategy_row(res)}
                             for name, res in base.items()]
        main, bench = results[p.sizing, p.entry_band], base["buy_hold"]
        years = R.by_year(main.net, bench.net, run.preds, bpy)
        regimes = R.by_regime(main.net, bench.net, run.preds, regime, bpy)
        mc = R.monte_carlo(main.trades, bt.monte_carlo)
        sens = R.sensitivity(run, market, p.sizing, cfg)
        imp = _importance(run, bt.top_features)
        out["by_year"] += [{**ident, **r} for r in years]
        out["by_regime"] += [{**ident, **r} for r in regimes]
        out["monte_carlo"].append({**ident, **mc})
        out["sensitivity"] += sens
        out["importance"] += [{**ident, **r} for r in imp.to_dict("records")]
        other = next(s for s in ("unit", "vol_target") if s != p.sizing)
        net = {"Model (primary)": main.net}
        if (other, p.entry_band) in results:
            label = "Model, unit size" if other == "unit" else "Model, vol target"
            net[label] = results[other, p.entry_band].net
        net.update({"Buy & hold": bench.net, "MA crossover": base["ma_cross"].net})
        out["details"].append(Detail(
            run.symbol, run.horizon, net, reliability(run.preds, cfg.modeling.reliability_bins),
            years, regimes, mc, sens, imp))
    return out


def run(cfg: AppConfig, symbols: list[str], load: Callable[[str], FeatureInputs],
        reuse: bool = False) -> ReportData:
    """``load`` must return development inputs; anything reaching into the holdout
    raises ``HoldoutAccessError``. ``reuse`` skips training when cached predictions exist."""
    tables: dict[str, list] = {}
    versions: dict[str, str] = {}
    spans = []
    for symbol in symbols:
        inputs = load(symbol)
        market = market_from_inputs(inputs, cfg)
        fingerprint = run_fingerprint(inputs, cfg)
        runs = load_runs(cfg, symbol, fingerprint) if reuse else None
        if runs is None:
            runs = predict_symbol(inputs, cfg, symbol)
            save_runs(runs, cfg, fingerprint)
        versions[symbol] = data_version(inputs.ohlcv)
        spans += [runs[0].preds.index[0], runs[0].preds.index[-1]]
        for name, rows in evaluate_runs(runs, market, cfg).items():
            tables.setdefault(name, []).extend(rows)

    prior = load_trials(cfg)
    models = R.flag_against_baselines(pd.DataFrame(tables["models"]),
                                      pd.DataFrame(tables["baselines"]))
    models = R.deflate(models, prior["sr_bar"])
    for symbol in symbols:
        rows = models[models["symbol"] == symbol].to_dict("records")
        log_rows(rows, cfg, {"data_version": versions[symbol], "phase": "backtest"})

    forecast = save(tables["forecast"], cfg, "backtest_forecast")
    save(models.to_dict("records"), cfg, "backtest_strategies")
    baselines = save(tables["baselines"], cfg, "backtest_baselines")
    for name in ("by_year", "by_regime", "monte_carlo", "sensitivity", "importance"):
        save(tables[name], cfg, f"backtest_{name}")
    data = ReportData(forecast, models, baselines, tables["details"], {
        "span": f"{min(spans):%Y-%m-%d} to {max(spans):%Y-%m-%d}",
        "generated": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC",
        "prior_trials": len(prior), "n_trials": int(models["n_trials"].iloc[0]),
    })
    path = Path(cfg.backtest.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data, cfg), encoding="utf-8", newline="\n")
    log.info("report written to %s", path)
    return data
