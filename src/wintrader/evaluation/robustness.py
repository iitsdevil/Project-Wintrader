"""Robustness checks: per year, per market regime, trade-order resampling, sensitivity
to thresholds and fees, and the Deflated Sharpe Ratio over every variant ever tried."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.config import AppConfig, MarketRegimeConfig, MonteCarloConfig
from wintrader.evaluation.engine import Market, Run, model_position, simulate

REGIMES = ("bull", "sideways", "bear")


def market_regime(close: pd.Series, cfg: MarketRegimeConfig) -> pd.Series:
    """bull / bear / sideways for each bar, from the trailing return up to the PREVIOUS
    close - so the label of a bar is known before that bar starts."""
    trailing = close.shift(1) / close.shift(1 + cfg.window) - 1
    label = pd.Series(
        np.select([trailing > cfg.threshold, trailing < -cfg.threshold], ["bull", "bear"],
                  default="sideways"), index=close.index)
    return label.where(trailing.notna(), "unknown")


def period_stats(net: pd.Series, bars_per_year: int) -> dict[str, float]:
    if net.empty:
        return {"ret": float("nan"), "ann_return": float("nan"), "sharpe": float("nan"),
                "max_drawdown": float("nan")}
    equity = (1 + net).cumprod()
    sd = net.std()
    return {
        "ret": float(equity.iloc[-1] - 1),
        "ann_return": float(net.mean() * bars_per_year),
        "sharpe": float(net.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


def _accuracy(preds: pd.DataFrame) -> float:
    ev = preds.dropna(subset=["y_ret"])
    return M.accuracy(ev["y_up"].to_numpy(), ev["p_up"].to_numpy()) if len(ev) else float("nan")


def _grouped(net: pd.Series, bench: pd.Series, preds: pd.DataFrame, key: pd.Series,
             name: str, bars_per_year: int) -> list[dict[str, Any]]:
    rows = []
    for value in pd.unique(key.dropna()):
        mask = key == value
        s, b = period_stats(net[mask], bars_per_year), period_stats(bench[mask], bars_per_year)
        rows.append({
            name: value, "bars": int(mask.sum()), "share": float(mask.mean()),
            "ret": s["ret"], "ann_return": s["ann_return"], "sharpe": s["sharpe"],
            "max_drawdown": s["max_drawdown"],
            "ret_buy_hold": b["ret"], "ann_return_buy_hold": b["ann_return"],
            "sharpe_buy_hold": b["sharpe"], "acc": _accuracy(preds[mask.reindex(preds.index)]),
            "beats_buy_hold": bool(s["sharpe"] > b["sharpe"] and s["ret"] > b["ret"]),
        })
    return rows


def by_year(net: pd.Series, bench: pd.Series, preds: pd.DataFrame,
            bars_per_year: int) -> list[dict[str, Any]]:
    """Strategy vs buy-and-hold in each calendar year of the out-of-sample span."""
    years = pd.Series(pd.DatetimeIndex(net.index).year, index=net.index)
    return _grouped(net, bench, preds, years, "year", bars_per_year)


def by_regime(net: pd.Series, bench: pd.Series, preds: pd.DataFrame, regime: pd.Series,
              bars_per_year: int) -> list[dict[str, Any]]:
    """Strategy vs buy-and-hold in bull, sideways and bear markets. Returns within a
    regime are not contiguous, so ``ret`` compounds scattered bars; compare the
    annualised mean and the Sharpe ratio instead."""
    key = regime.reindex(net.index)
    rows = _grouped(net, bench, preds, key.where(key.isin(REGIMES)), "regime", bars_per_year)
    return sorted(rows, key=lambda r: REGIMES.index(r["regime"]))


def _max_drawdowns(paths: np.ndarray) -> np.ndarray:
    equity = np.cumprod(1 + paths, axis=1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=1), 1.0)
    return (equity / peak - 1).min(axis=1)


def monte_carlo(trades: pd.Series, cfg: MonteCarloConfig) -> dict[str, float]:
    """Resample the realised trades.

    Reordering (permutation) keeps the total return and asks how much of the realised
    drawdown was down to the order the trades happened to come in. Bootstrapping (with
    replacement) asks how the total return itself would vary. Both treat trades as
    independent, which understates risk when losses cluster."""
    out = {"n_trades": float(len(trades))}
    keys = ("mc_dd_median", "mc_dd_p95", "mc_ret_p05", "mc_ret_median", "mc_ret_p95",
            "mc_prob_loss")
    if len(trades) < cfg.min_trades:
        return {**out, **dict.fromkeys(keys, float("nan"))}
    r = trades.to_numpy()
    rng = np.random.default_rng(cfg.seed)
    dds, rets = [], []
    chunk = max(1, min(cfg.n_paths, 2_000_000 // len(r)))  # bound memory
    for start in range(0, cfg.n_paths, chunk):
        k = min(chunk, cfg.n_paths - start)
        dds.append(_max_drawdowns(rng.permuted(np.tile(r, (k, 1)), axis=1)))
        rets.append(np.prod(1 + rng.choice(r, size=(k, len(r))), axis=1) - 1)
    dd, ret = np.concatenate(dds), np.concatenate(rets)
    return {
        **out,
        "mc_dd_median": float(np.median(dd)),
        "mc_dd_p95": float(np.quantile(dd, 0.05)),  # worse than this in 5% of orderings
        "mc_ret_p05": float(np.quantile(ret, 0.05)),
        "mc_ret_median": float(np.median(ret)),
        "mc_ret_p95": float(np.quantile(ret, 0.95)),
        "mc_prob_loss": float((ret < 0).mean()),
    }


def sensitivity(run: Run, market: Market, sizing: str, cfg: AppConfig) -> list[dict[str, Any]]:
    """Sharpe and return for every entry threshold x taker fee. Reported to show how
    fragile the result is; nothing is selected from this grid."""
    rows = []
    for band in cfg.backtest.entry_bands:
        position = model_position(run.preds, run.h, band, sizing, cfg)
        for fee in cfg.backtest.fee_bps:
            stats = simulate(position, market, cfg, fee_bps=fee).stats
            rows.append({
                "symbol": run.symbol, "horizon": run.horizon, "window": run.window,
                "sizing": sizing, "entry_band": band, "fee_bps": fee,
                "sharpe": stats["sharpe"], "total_return": stats["total_return"],
                "exposure": stats["exposure"],
            })
    return rows


def deflate(rows: pd.DataFrame, prior_sr: pd.Series) -> pd.DataFrame:
    """Add the Deflated Sharpe Ratio to every model row. The trial count is every
    variant in ``rows`` plus every earlier research trial (``prior_sr``, their per-bar
    Sharpe ratios); the Sharpe variance is taken across all of them."""
    all_sr = pd.concat([rows["sr_bar"], prior_sr], ignore_index=True)
    n_trials, sr_var = len(all_sr), float(all_sr.var())
    out = rows.copy()
    out["dsr"] = [
        M.deflated_sharpe(r.sr_bar, int(r.n_bars), r.skew, r.kurt, n_trials, sr_var)
        for r in rows.itertuples()
    ]
    out["n_trials"] = n_trials
    return out


def flag_against_baselines(models: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Compare each model row with the naive strategies on the same asset and horizon.

    ``beats_buy_hold``: higher Sharpe AND higher total return than spot buy-and-hold.
    ``beats_all_baselines``: that, plus a higher Sharpe than every other naive strategy
    (volatility-targeted buy-and-hold, MA crossover, reversal) and a positive return."""
    key = ["symbol", "horizon"]
    wide = baselines.pivot_table(index=key, columns="variant", values=["sharpe", "total_return"])
    wide.columns = [f"{metric}_{variant}" for metric, variant in wide.columns]
    out = models.join(wide, on=key)
    out["beats_buy_hold"] = (out["sharpe"] > out["sharpe_buy_hold"]) & (
        out["total_return"] > out["total_return_buy_hold"])
    naive = [f"sharpe_{n}" for n in ("buy_hold_vol_target", "ma_cross", "reversal")]
    out["best_baseline_sharpe"] = out[["sharpe_buy_hold", *naive]].max(axis=1)
    out["beats_all_baselines"] = out["beats_buy_hold"] & (
        out["sharpe"] > out[naive].max(axis=1)) & (out["total_return"] > 0)
    return out
