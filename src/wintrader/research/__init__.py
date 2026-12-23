"""Research studies on development data. ``run_step`` is the CLI entry point."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from wintrader import metrics as M
from wintrader.config import AppConfig
from wintrader.features.inputs import FeatureInputs
from wintrader.research.archive import CLOSED_STEPS, require_open
from wintrader.research.common import TRIAL_FILES, DevData, load_trials, prepare, save
from wintrader.research.studies import snr_study, volatility_study
from wintrader.tracking import data_version, feature_set_hash, log_rows

log = logging.getLogger(__name__)
__all__ = ["TRIAL_FILES", "run_step", "summarize"]
STEPS = ("snr", "selection", "ablation", "deadzone", "volatility", "models", "sequence",
         "regime", "tuning", "stable", "execution", "orderflow", "sizing", "news_events",
         "news_history", "summary")


def summarize(cfg: AppConfig) -> pd.DataFrame:
    """One table of every traded variant vs the baselines, with the Deflated Sharpe Ratio.

    The number of trials is ALL traded model variants found in the results folder,
    across assets, horizons and studies; the Sharpe variance is taken across them."""
    d = Path(cfg.research.results_dir)
    trials = load_trials(cfg)
    base = pd.read_csv(d / "baselines.csv")
    n_trials, sr_var = len(trials), float(trials["sr_bar"].var())
    trials["dsr"] = [
        M.deflated_sharpe(r.sr_bar, int(r.n_bars), r.skew, r.kurt, n_trials, sr_var)
        for r in trials.itertuples()
    ]
    key = ["symbol", "horizon"]
    # The model-family study covers every horizon and carries the rule baselines with
    # it; use those where the ablation baselines (research horizons only) have no row.
    extra = d / "models_direction.csv"
    rules = pd.read_csv(extra) if extra.exists() else pd.DataFrame(columns=base.columns)
    for name in ("buy_hold", "ma_cross", "reversal"):
        b = base[base["variant"] == name].set_index(key)[["sharpe", "total_return"]]
        fallback = rules[rules["variant"] == name].set_index(key)[["sharpe", "total_return"]]
        b = pd.concat([b, fallback[~fallback.index.isin(b.index)]]).add_suffix(f"_{name}")
        trials = trials.join(b, on=key)
        if name == "buy_hold":
            # Buy-and-hold does not depend on the horizon (only the evaluated span shifts
            # by a few bars), so a missing horizon takes the asset's average.
            per_symbol = b.groupby(level="symbol").mean()
            for col in b.columns:
                trials[col] = trials[col].fillna(trials["symbol"].map(per_symbol[col]))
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


def _run_modeling(step: str, cfg: AppConfig, symbols: list[str],
                  data: Callable[[str], DevData]) -> pd.DataFrame:
    from wintrader.research.archive.modeling import STUDIES, plot_reliability

    tables: dict[str, list[dict]] = {}
    for symbol in symbols:
        d = data(symbol)
        result = STUDIES[step](d, cfg)
        tags = {"data_version": data_version(d.ohlcv), "all_features_hash": feature_set_hash(d.x)}
        for name, rows in result.items():
            tables.setdefault(name, []).extend(rows)
            if rows and "step" in rows[0]:  # one MLflow run per evaluated variant
                log_rows(rows, cfg, tags)
    saved = {name: save(rows, cfg, name) for name, rows in tables.items() if rows}
    if "reliability" in saved:
        plot_reliability(saved["reliability"], Path(cfg.research.results_dir) / "reliability.png")
    return next(iter(saved.values()))


def run_step(step: str, cfg: AppConfig, symbols: list[str],
             load: Callable[[str], FeatureInputs]) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    if step == "summary":
        print(summarize(cfg).round(4).to_string(index=False))
        return
    if step == "news_vol":
        from wintrader.research.studies import NEWS_VOL_RULE, news_volatility_study

        groups = list(dict.fromkeys([*cfg.features.groups, "news"]))
        on = cfg.model_copy(update={"features": cfg.features.model_copy(update={"groups": groups})})
        horizons = ["1h", "4h", "1d"]
        rows = [r for s in symbols
                for r in news_volatility_study(prepare(load(s), on, s), on, horizons)]
        table = save(rows, cfg, "news_vol")
        cols = ["symbol", "horizon", "qlike_without", "qlike_with", "rmse_without", "rmse_with",
                "folds_improved", "delta_fold_t", "improved"]
        print(table[cols].round(5).to_string(index=False))
        cells = int(table["improved"].sum())
        verdict = "PASSES" if cells >= NEWS_VOL_RULE else "does not pass"
        print(f"\n{cells} of {len(table)} cells improved; the rule needs {NEWS_VOL_RULE}: {verdict}.")
        return
    if step == "news_history":
        from wintrader.research.news_history import build
        from wintrader.store import ParquetStore

        frame = build(cfg, ParquetStore(cfg.data.data_dir), cfg.data.start,
                      cfg.evaluation.holdout_start)
        print(frame.describe().round(4).to_string())
        return
    if step == "news_events":
        from wintrader.research.news_events import run as news_events
        from wintrader.store import ParquetStore

        table = news_events(cfg, ParquetStore(cfg.data.data_dir))
        cols = ["event", "coin", "first_report", "gdelt_delay_min", "move_15m", "move_1h",
                "move_by_gdelt", "move_24h", "share_of_24h_move_done_by_gdelt"]
        print(table[cols].round(4).to_string(index=False))
        return
    if step == "sizing":
        from wintrader.research.sizing import run_study as sizing_study
        from wintrader.research.sizing import verdicts

        table = sizing_study(cfg, load)
        cols = ["symbol", "horizon", "variant", "sharpe", "max_drawdown", "total_return",
                "turnover_per_year", "realised_vol", "avg_abs_position"]
        shown = table[table["primary"].fillna(True).astype(bool)]
        print(shown[cols].round(3).to_string(index=False))
        print(verdicts(table).to_string(index=False))
        return
    if step in CLOSED_STEPS:
        require_open(cfg, f"research --step {step}")
    # Imported here, not at the top: the served pipeline uses this package's helpers and
    # must never load archived research code.
    from wintrader.research.archive.direction import (
        ablation_study,
        deadzone_study,
        orderflow_study,
        selection_study,
    )

    if step == "execution":
        from wintrader.research.archive.execution import run_study  # needs the evaluation engine

        table = run_study(cfg, symbols, load)
        nested = table[table["variant"] == "nested"]
        print(nested.dropna(axis=1, how="all").round(4).to_string(index=False))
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
        rows, stability = list[dict](), list[dict]()
        for s in symbols:
            r, st = selection_study(data(s), cfg)
            rows, stability = rows + r, stability + st
        table = save(rows, cfg, "selection")
        save(stability, cfg, "selection_stability")
    elif step == "ablation":
        rows, baselines = list[dict](), list[dict]()
        for s in symbols:
            r, b = ablation_study(data(s), cfg)
            rows, baselines = rows + r, baselines + b
        table = save(rows, cfg, "ablation")
        save(baselines, cfg, "baselines")
    elif step == "deadzone":
        table = save([r for s in symbols for r in deadzone_study(data(s), cfg)], cfg, "deadzone")
    elif step == "orderflow":
        # the study needs the group built even while it is off in the default config
        groups = list(dict.fromkeys([*cfg.features.groups, "orderflow"]))
        on = cfg.model_copy(update={"features": cfg.features.model_copy(update={"groups": groups})})
        table = save([r for s in symbols for r in orderflow_study(prepare(load(s), on, s), on)],
                     cfg, "orderflow")
    elif step == "volatility":
        table = save([r for s in symbols for r in volatility_study(data(s), cfg)], cfg,
                     "volatility")
    elif step in ("models", "sequence", "regime", "tuning", "stable"):
        table = _run_modeling(step, cfg, symbols, data)
    else:
        raise ValueError(f"unknown research step: {step!r}")
    print(table.round(4).to_string(index=False))
