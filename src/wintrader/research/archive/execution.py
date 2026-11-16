"""Execution study: can trading LESS turn the forecasts into a strategy after costs?

The Phase 4 backtest showed a small edge before costs that turnover destroys. This
study keeps the models and their out-of-sample forecasts exactly as they are and only
changes how a forecast becomes a position:

* hysteresis   enter when P(up) is ``enter`` away from 0.5, leave only when it falls
               back inside ``exit`` (exit < enter), so noise around the threshold does
               not flip the position
* minimum hold a position is kept for at least ``min_hold`` bars
* cost filter  a new position is opened only if the median return forecast is at
               least ``k`` round-trip costs in the trade's direction

Every rule looks at the current and earlier bars only. The grid is fixed in the config
and every combination counts as a trial for the Deflated Sharpe Ratio. The ``nested``
variant picks, for each test fold, the rule with the best after-cost result on EARLIER
folds (or stays flat if none made money), so its result involves no hindsight.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader.backtest import overlap_position
from wintrader.config import AppConfig
from wintrader.evaluation import robustness as R
from wintrader.evaluation.engine import (
    Market,
    Run,
    load_runs,
    market_from_inputs,
    run_fingerprint,
    simulate,
    simulate_baselines,
    strategy_row,
    vol_scale,
)
from wintrader.features.inputs import FeatureInputs
from wintrader.models.gbm import quantile_columns
from wintrader.research.archive import closed_study
from wintrader.research.common import load_trials, save

log = logging.getLogger(__name__)
STEP = "execution"
Rule = tuple[float, float, int, float]  # enter, exit, min_hold, cost multiple


def sticky_signal(p_up: pd.Series, enter: float, exit_: float, min_hold: int,
                  allow_short: bool, long_ok: pd.Series | None = None,
                  short_ok: pd.Series | None = None) -> pd.Series:
    """+1 / 0 / -1 with memory. Flat -> long when P(up) > 0.5 + enter (and ``long_ok``);
    long -> flat when P(up) <= 0.5 + exit; mirrored for shorts. A position younger than
    ``min_hold`` bars is never changed. Bar t uses values at or before t only; a
    missing probability counts as 0.5."""
    p = p_up.fillna(0.5).to_numpy()
    ok_long = np.ones(len(p), bool) if long_ok is None else long_ok.to_numpy(bool)
    ok_short = np.ones(len(p), bool) if short_ok is None else short_ok.to_numpy(bool)
    out = np.zeros(len(p))
    state, age = 0.0, 0
    for t in range(len(p)):
        if state != 0.0 and age < min_hold:
            age += 1
            out[t] = state
            continue
        want_long = p[t] > 0.5 + enter and ok_long[t]
        want_short = allow_short and p[t] < 0.5 - enter and ok_short[t]
        new = state
        if state > 0:
            new = -1.0 if want_short else (1.0 if p[t] > 0.5 + exit_ else 0.0)
        elif state < 0:
            new = 1.0 if want_long else (-1.0 if p[t] < 0.5 - exit_ else 0.0)
        elif want_long:
            new = 1.0
        elif want_short:
            new = -1.0
        age = 1 if new != state else age + 1
        state = new
        out[t] = state
    return pd.Series(out, index=p_up.index)


def round_trip_cost(cfg: AppConfig) -> float:
    """Fees and slippage of entering and leaving a position, as a return."""
    return 2 * (cfg.costs.taker_fee_bps + cfg.costs.slippage_bps) / 1e4


def rules(cfg: AppConfig) -> list[Rule]:
    e = cfg.research.execution
    return [(enter, exit_, hold, k) for enter, exit_ in e.bands
            for hold in e.min_hold_bars for k in e.cost_multiples]


def rule_name(rule: Rule) -> str:
    enter, exit_, hold, k = rule
    return f"enter={enter:g}/exit={exit_:g}/hold={hold}/cost={k:g}"


def is_reference(rule: Rule, cfg: AppConfig) -> bool:
    """The rule that reproduces the backtest's primary strategy (already a trial)."""
    enter, exit_, hold, k = rule
    return enter == exit_ == cfg.backtest.primary.entry_band and hold <= 1 and k == 0


def rule_position(preds: pd.DataFrame, h: int, rule: Rule, cfg: AppConfig) -> pd.Series:
    """Sticky signal, volatility-target sized, held as ``h`` overlapping sub-positions
    (the same sizing and holding as the backtest's primary strategy)."""
    enter, exit_, hold, k = rule
    long_ok = short_ok = None
    if k > 0:
        qcols = quantile_columns(cfg.targets.quantiles)
        median = preds[qcols[len(qcols) // 2]]
        need = k * round_trip_cost(cfg)
        long_ok, short_ok = median >= need, median <= -need
    signal = sticky_signal(preds["p_up"], enter, exit_, hold, cfg.strategy.allow_short,
                           long_ok, short_ok)
    return overlap_position(signal * vol_scale(preds["vol"], h, cfg), h)


def nested_choice(fold_net: pd.DataFrame, min_prior: int) -> list[str | None]:
    """For each fold (row, in time order) the column with the highest total net return
    over all EARLIER folds, or None (stay flat) when there are fewer than ``min_prior``
    earlier folds or no column made money on them."""
    before = fold_net.cumsum().shift(1)
    out: list[str | None] = []
    for i in range(len(fold_net)):
        if i < min_prior:
            out.append(None)
            continue
        best = before.iloc[i].idxmax()
        out.append(best if before.iloc[i][best] > 0 else None)
    return out


def study_run(run: Run, market: Market, cfg: AppConfig) -> tuple[list[dict], list[dict]]:
    """(model rows, baseline rows) for one asset and horizon."""
    ident = {"step": STEP, "symbol": run.symbol, "horizon": run.horizon}
    fold = run.preds["fold"]
    positions, nets, rows = {}, {}, []
    for rule in rules(cfg):
        name = rule_name(rule)
        positions[name] = rule_position(run.preds, run.h, rule, cfg)
        res = simulate(positions[name], market, cfg)
        nets[name] = res.net
        rows.append({
            **ident, "variant": name,
            "kind": "reference" if is_reference(rule, cfg) else "model",
            "enter": rule[0], "exit": rule[1], "min_hold": rule[2], "cost_multiple": rule[3],
            **strategy_row(res),
        })
    fold_net = pd.DataFrame(nets).groupby(fold).sum().sort_index()
    chosen = nested_choice(fold_net, cfg.research.execution.min_prior_folds)
    by_fold = dict(zip(fold_net.index, chosen, strict=True))
    position = pd.Series(0.0, index=run.preds.index)
    for f, name in by_fold.items():
        if name is not None:
            position[fold == f] = positions[name][fold == f]
    used = [c for c in chosen if c is not None]
    rows.append({
        **ident, "variant": "nested", "kind": "model",
        "folds_trading": len(used) / len(chosen),
        "most_chosen": pd.Series(used).mode().iloc[0] if used else "",
        **strategy_row(simulate(position, market, cfg)),
    })
    base = [{**ident, "variant": k, **strategy_row(v)}
            for k, v in simulate_baselines(run.preds.index, market, run.h, cfg).items()]
    return rows, base


def _prior_sharpes(cfg: AppConfig) -> pd.Series:
    """Per-bar Sharpe of every earlier trial: research studies (without an earlier run
    of this study) and the backtest grid."""
    trials = load_trials(cfg)
    if "step" in trials:
        trials = trials[trials["step"] != STEP]
    parts = [trials["sr_bar"]]
    path = Path(cfg.research.results_dir) / "backtest_strategies.csv"
    if path.exists():
        parts.append(pd.read_csv(path)["sr_bar"])
    return pd.concat(parts, ignore_index=True).dropna()


@closed_study
def run_study(cfg: AppConfig, symbols: list[str],
              load: Callable[[str], FeatureInputs]) -> pd.DataFrame:
    """Runs on the cached walk-forward predictions of ``wintrader backtest`` (primary
    training window), so no model is retrained. ``load`` returns development inputs."""
    window = cfg.backtest.primary.window
    rows: list[dict[str, Any]] = []
    base: list[dict[str, Any]] = []
    for symbol in symbols:
        inputs = load(symbol)
        cached = load_runs(cfg, symbol, run_fingerprint(inputs, cfg))
        if cached is None:
            raise FileNotFoundError(
                f"no cached walk-forward predictions for {symbol} that match the current "
                "data and settings: run `wintrader backtest` first")
        market = market_from_inputs(inputs, cfg)
        for run in (r for r in cached if r.window == window):
            r, b = study_run(run, market, cfg)
            rows, base = rows + r, base + b
            log.info("%s %s: %d rules + nested", symbol, run.horizon, len(r) - 1)
    table = R.flag_against_baselines(pd.DataFrame(rows), pd.DataFrame(base))
    new = table["kind"] == "model"  # the reference is an existing trial, not a new one
    deflated = R.deflate(table[new], _prior_sharpes(cfg))
    table["dsr"] = deflated["dsr"].reindex(table.index)
    table["n_trials"] = int(deflated["n_trials"].iloc[0])
    return save(table.to_dict("records"), cfg, STEP)
