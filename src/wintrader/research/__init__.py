"""Research studies on development data. ``run_step`` is the CLI entry point."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from wintrader import metrics as M
from wintrader.config import AppConfig
from wintrader.features.inputs import FeatureInputs
from wintrader.research.common import DevData, prepare, save
from wintrader.research.studies import (
    ablation_study,
    deadzone_study,
    selection_study,
    snr_study,
    volatility_study,
)

log = logging.getLogger(__name__)
TRIAL_STEPS = ("ablation", "selection", "deadzone")  # every model variant that was traded


def summarize(cfg: AppConfig) -> pd.DataFrame:
    """One table of every variant vs the baselines, with the Deflated Sharpe Ratio.

    The number of trials is ALL traded model variants across assets and horizons, and
    the Sharpe variance is taken across those same trials."""
    d = Path(cfg.research.results_dir)
    trials = pd.concat([pd.read_csv(d / f"{s}.csv") for s in TRIAL_STEPS], ignore_index=True)
    base = pd.read_csv(d / "baselines.csv")
    n_trials, sr_var = len(trials), float(trials["sr_bar"].var())
    trials["dsr"] = [
        M.deflated_sharpe(r.sr_bar, int(r.n_bars), r.skew, r.kurt, n_trials, sr_var)
        for r in trials.itertuples()
    ]
    key = ["symbol", "horizon"]
    for name in ("buy_hold", "ma_cross", "reversal"):
        b = base[base["variant"] == name].set_index(key)
        trials = trials.join(b[["sharpe", "total_return"]].add_suffix(f"_{name}"), on=key)
    trials["beats_buy_hold"] = (trials["sharpe"] > trials["sharpe_buy_hold"]) & (
        trials["total_return"] > trials["total_return_buy_hold"])
    trials["beats_all_naive"] = trials["beats_buy_hold"] & (
        trials["sharpe"] > trials[["sharpe_ma_cross", "sharpe_reversal"]].max(axis=1)
    ) & (trials["total_return"] > 0)
    trials["n_trials"] = n_trials
    cols = ["symbol", "horizon", "step", "variant", "acc", "acc_se", "acc_fold_std", "brier",
            "brier_prior", "coverage", "hit_rate", "total_return", "sharpe", "max_drawdown",
            "folds_profitable", "sharpe_buy_hold", "total_return_buy_hold", "sharpe_ma_cross",
            "sharpe_reversal", "beats_buy_hold", "beats_all_naive", "dsr", "n_trials"]
    table = trials[cols].sort_values(["symbol", "horizon", "sharpe"], ascending=[True, True, False])
    save(table.to_dict("records"), cfg, "summary")
    return table


def run_step(step: str, cfg: AppConfig, symbols: list[str],
             load: Callable[[str], FeatureInputs]) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    if step == "summary":
        print(summarize(cfg).round(4).to_string(index=False))
        return

    def data(symbol: str) -> DevData:
        d = prepare(load(symbol), cfg, symbol)
        log.info("%s development data: %d rows x %d features, %s -> %s", symbol, *d.x.shape,
                 d.x.index[0], d.x.index[-1])
        return d

    if step == "snr":
        table = snr_study(data(cfg.research.snr_symbol), cfg)
        save(table.to_dict("records"), cfg, "snr")
    elif step == "selection":
        rows, stability = [], []
        for s in symbols:
            r, st = selection_study(data(s), cfg)
            rows, stability = rows + r, stability + st
        table = save(rows, cfg, "selection")
        save(stability, cfg, "selection_stability")
    elif step == "ablation":
        rows, baselines = [], []
        for s in symbols:
            r, b = ablation_study(data(s), cfg)
            rows, baselines = rows + r, baselines + b
        table = save(rows, cfg, "ablation")
        save(baselines, cfg, "baselines")
    elif step == "deadzone":
        table = save([r for s in symbols for r in deadzone_study(data(s), cfg)], cfg, "deadzone")
    elif step == "volatility":
        table = save([r for s in symbols for r in volatility_study(data(s), cfg)], cfg,
                     "volatility")
    else:
        raise ValueError(f"unknown research step: {step!r}")
    print(table.round(4).to_string(index=False))
