"""Risk-sizing study: does scaling a long position by PREDICTED volatility beat simply
holding? (``wintrader research --step sizing``)

This is not direction research: the position is always long, and only its size
changes. It asks whether the one forecast that validation says is useful, volatility,
is worth using.

For every horizon whose out-of-sample volatility forecast is cached, hold spot with

    size = min(max_leverage, target_vol / forecast annualised vol)

and compare, on exactly the same bars and after the same costs, with

* ``buy_hold``    always fully invested
* ``naive``       the same rule fed with trailing realised volatility
* ``constant``    a fixed size equal to the strategy's own average size: what you get
                  from simply holding less, with no forecast at all (a benchmark that
                  uses hindsight for its one number, shown to separate "less exposure"
                  from "better-timed exposure")

Fixed before the first run:

* The grid is ``research.sizing`` in the config; every model-forecast combination is a
  trial. ``rebalance_band`` = 0.1 (trade only when the wanted size differs from the held
  size by more than 10% of it) is the primary setting; 0 is shown as a sensitivity.
* Vol targeting is called USEFUL for a horizon only if, at every target and after
  costs, it has a higher Sharpe AND a smaller maximum drawdown than buy-and-hold, AND a
  higher Sharpe than the constant-size benchmark.
* The model forecast is called BETTER THAN NAIVE only if it has a higher Sharpe than the
  naive rule at every target.

Spot holdings pay no funding. The forecast for bar t uses data up to the close of t and
the trade is filled one bar later (``backtest.latency_bars``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from wintrader.config import AppConfig
from wintrader.evaluation.engine import (
    Market,
    Run,
    load_runs,
    market_from_inputs,
    naive_vol,
    run_fingerprint,
    simulate,
    strategy_row,
)
from wintrader.features.inputs import FeatureInputs
from wintrader.research.common import save

log = logging.getLogger(__name__)
STEP = "sizing"


def target_size(vol_h: pd.Series, h: int, target: float, max_leverage: float,
                bars_per_year: int) -> pd.Series:
    """Position size that aims at ``target`` annualised volatility, given a forecast
    of volatility over the next ``h`` bars. No forecast means no position."""
    annual = vol_h / np.sqrt(h) * np.sqrt(bars_per_year)
    return (target / annual.where(annual > 0)).clip(upper=max_leverage).fillna(0.0)


def banded(wanted: pd.Series, band: float) -> pd.Series:
    """Hold the current size until the wanted size differs from it by more than
    ``band`` (relative to the held size). ``band`` = 0 follows the wanted size exactly."""
    if band <= 0:
        return wanted
    w = wanted.to_numpy()
    out = np.empty(len(w))
    held = 0.0
    for i, x in enumerate(w):
        if held == 0.0 or abs(x - held) > band * held:
            held = x
        out[i] = held
    return pd.Series(out, index=wanted.index)


def _row(res: Any, bars_per_year: int) -> dict[str, float]:
    row = strategy_row(res)
    row["realised_vol"] = float(res.net.std() * np.sqrt(bars_per_year))
    return row


def study_run(run: Run, market: Market, cfg: AppConfig) -> list[dict[str, Any]]:
    s, bpy = cfg.research.sizing, cfg.evaluation.bars_per_year
    idx = run.preds.index
    ident = {"step": STEP, "symbol": run.symbol, "horizon": run.horizon}
    sources = {"model": run.preds["vol"], "naive": naive_vol(market.close, run.h, cfg).reindex(idx)}
    hold = _row(simulate(pd.Series(1.0, index=idx), market, cfg, charge_funding=False), bpy)
    rows: list[dict[str, Any]] = [{**ident, "variant": "buy_hold", "kind": "baseline", **hold}]
    for target in s.targets:
        for band in s.rebalance_bands:
            done: dict[str, dict[str, float]] = {}
            for source, vol in sources.items():
                size = banded(target_size(vol, run.h, target, s.max_leverage, bpy), band)
                done[source] = _row(simulate(size, market, cfg, charge_funding=False), bpy)
            average = done["model"]["avg_abs_position"]
            done["constant"] = _row(simulate(pd.Series(average, index=idx), market, cfg,
                                             charge_funding=False), bpy)
            for source, stats in done.items():
                rows.append({
                    **ident, "variant": f"{source}/target={target:g}/band={band:g}",
                    "kind": "model" if source == "model" else "baseline", "source": source,
                    "target_vol": target, "rebalance_band": band,
                    "primary": band == s.primary_band, **stats,
                    "sharpe_buy_hold": hold["sharpe"],
                    "max_drawdown_buy_hold": hold["max_drawdown"],
                    "beats_buy_hold": bool(stats["sharpe"] > hold["sharpe"]
                                           and stats["max_drawdown"] > hold["max_drawdown"]),
                })
            model = rows[-3]
            model["sharpe_naive"] = done["naive"]["sharpe"]
            model["sharpe_constant"] = done["constant"]["sharpe"]
    return rows


def verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """The two pre-set questions, per asset and horizon, on the primary band."""
    m = table[(table["kind"] == "model") & table["primary"]]
    out = []
    for (symbol, horizon), g in m.groupby(["symbol", "horizon"], sort=False):
        out.append({
            "symbol": symbol, "horizon": horizon, "targets": len(g),
            "useful": bool((g["beats_buy_hold"] & (g["sharpe"] > g["sharpe_constant"])).all()),
            "better_than_naive": bool((g["sharpe"] > g["sharpe_naive"]).all()),
        })
    return pd.DataFrame(out)


def run_study(cfg: AppConfig, load: Callable[[str], FeatureInputs]) -> pd.DataFrame:
    """Runs on the cached walk-forward predictions of ``wintrader backtest`` (primary
    training window): development data only, nothing is retrained."""
    s = cfg.research.sizing
    rows: list[dict[str, Any]] = []
    for symbol in s.symbols:
        inputs = load(symbol)
        cached = load_runs(cfg, symbol, run_fingerprint(inputs, cfg))
        if cached is None:
            raise FileNotFoundError(
                f"no cached walk-forward predictions for {symbol} that match the current "
                "data and settings: run `wintrader backtest` first")
        market = market_from_inputs(inputs, cfg)
        for run in cached:
            if run.window == cfg.backtest.primary.window and run.horizon in s.horizons:
                rows += study_run(run, market, cfg)
                log.info("%s %s: %d sizing variants", symbol, run.horizon, len(rows))
    return save(rows, cfg, STEP)
