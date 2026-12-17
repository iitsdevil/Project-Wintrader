"""The research studies. Each returns/saves tidy rows; none can see the holdout."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.config import AppConfig
from wintrader.cv import walk_forward_splits
from wintrader.models.gbm import VolModel
from wintrader.research.common import (
    DevData,
    direction_row,
    horizon_y,
    walk_forward_direction,
)

log = logging.getLogger(__name__)
SYNTHETIC = "synthetic_signal"


# --- step 2: synthetic predictive feature ---------------------------------------------
def synthetic_signal(y_ret: pd.Series, snr: float, seed: int) -> pd.Series:
    """Standardised forward return plus Gaussian noise with variance 1/snr.
    snr = 0 is pure noise. This is a deliberate oracle - it exists only inside the
    sanity study and is never part of the real feature matrix."""
    rng = np.random.default_rng(seed)
    noise = pd.Series(rng.normal(size=len(y_ret)), index=y_ret.index)
    if snr <= 0:
        return noise.where(y_ret.notna())
    return y_ret / y_ret.std() + noise / np.sqrt(snr)


def theoretical_accuracy(snr: float) -> float:
    """Best achievable sign accuracy for a Gaussian signal with this SNR."""
    rho = np.sqrt(snr / (1 + snr))
    return float(0.5 + np.arcsin(rho) / np.pi)


def snr_study(data: DevData, cfg: AppConfig) -> pd.DataFrame:
    r = cfg.research
    h = cfg.targets.horizons[r.snr_horizon]
    y = horizon_y(data, r.snr_horizon)
    base_cols = [n for g in r.ablation_base for n in data.registry.names(group=g)
                 if data.registry[n].timeframe == cfg.data.base_timeframe]
    rows = []
    for snr in r.snr_levels:
        x = data.x[base_cols].assign(**{SYNTHETIC: synthetic_signal(y["ret"], snr, cfg.model.seed)})
        preds = walk_forward_direction(x, y, h, cfg)
        rows.append(direction_row(
            "snr", f"snr={snr:g}", data.symbol, r.snr_horizon, h, preds, data.close, cfg,
            {"snr": snr, "acc_theoretical_max": theoretical_accuracy(snr)},
        ))
        log.info("snr=%g acc=%.4f (max %.4f) sharpe=%.2f", snr, rows[-1]["acc"],
                 rows[-1]["acc_theoretical_max"], rows[-1]["sharpe"])
    assert SYNTHETIC not in data.x.columns  # the oracle never entered the real matrix
    return pd.DataFrame(rows)


# --- step 6: volatility model vs GARCH(1,1) -------------------------------------------
def garch_params(returns: np.ndarray, scale: float) -> tuple[float, float, float]:
    """Fit a zero-mean GARCH(1,1) by maximum likelihood; (omega, alpha, beta) in the
    units of ``returns * scale``."""
    from arch import arch_model  # lazy: only this study needs it

    fit = arch_model(returns * scale, mean="zero", vol="garch", p=1, q=1, rescale=False).fit(
        disp="off", show_warning=False
    )
    return float(fit.params["omega"]), float(fit.params["alpha[1]"]), float(fit.params["beta[1]"])


def garch_forecast(
    returns: np.ndarray, params: tuple[float, float, float], horizon: int, initial_var: float
) -> np.ndarray:
    """Volatility forecast for bars t+1..t+horizon made at each bar t (after observing
    returns[t]), with FIXED parameters. Returns sqrt of the summed variance path."""
    omega, alpha, beta = params
    phi = alpha + beta
    out = np.empty(len(returns))
    var_t = initial_var  # conditional variance of returns[0]
    for t, r in enumerate(returns):
        nxt = omega + alpha * r * r + beta * var_t  # variance of bar t+1, known at t
        if phi < 1:
            uncond = omega / (1 - phi)
            total = horizon * uncond + (nxt - uncond) * (1 - phi**horizon) / (1 - phi)
        else:  # integrated case: the variance path drifts by omega per step
            total = horizon * nxt + omega * horizon * (horizon - 1) / 2
        out[t] = np.sqrt(max(total, 0.0))
        var_t = nxt
    return out


def volatility_study(data: DevData, cfg: AppConfig) -> list[dict]:
    rows = []
    scale = cfg.research.garch_scale
    r1 = np.log(data.close).diff().reindex(data.x.index).fillna(0.0).to_numpy()
    r2 = np.log(data.close).diff() ** 2
    for horizon, h in cfg.targets.horizons.items():
        y_vol = horizon_y(data, horizon)["vol"]
        w = max(h, cfg.evaluation.naive_vol_min_window)
        naive = np.sqrt(r2.rolling(w).mean() * h).reindex(data.x.index)
        parts = []
        for i, fold in enumerate(walk_forward_splits(len(data.x), h, cfg.cv)):
            x = data.x
            model = VolModel(cfg.model).fit(x.iloc[fold.fit], y_vol.iloc[fold.fit],
                                            x.iloc[fold.calib], y_vol.iloc[fold.calib])
            start, train_end, end = fold.fit[0], fold.calib[-1] + 1, fold.test[-1] + 1
            train = r1[start:train_end]
            params = garch_params(train, scale)  # estimated on training returns only
            path = garch_forecast(r1[start:end] * scale, params, h, float(np.var(train * scale)))
            parts.append(pd.DataFrame(
                {"model": model.predict(x.iloc[fold.test]),
                 "garch": path[fold.test - start] / scale,
                 "naive": naive.iloc[fold.test].to_numpy(), "fold": i,
                 "y": y_vol.iloc[fold.test].to_numpy()}, index=x.index[fold.test]))
        ev = pd.concat(parts).dropna(subset=["y"])
        yv = ev["y"].to_numpy()
        row: dict[str, Any] = {"step": "volatility", "symbol": data.symbol, "horizon": horizon,
                               "n_oos": len(ev), "folds": int(ev["fold"].nunique())}
        for name in ("model", "garch", "naive"):
            row[f"qlike_{name}"] = M.qlike(yv, ev[name].to_numpy())
            row[f"rmse_{name}"] = M.rmse(yv, ev[name].to_numpy())
        per_fold = ev.groupby("fold").apply(lambda g: pd.Series({
            n: M.qlike(g["y"].to_numpy(), g[n].to_numpy()) for n in ("model", "garch", "naive")}))
        row["folds_model_beats_garch"] = float((per_fold["model"] < per_fold["garch"]).mean())
        row["folds_model_beats_naive"] = float((per_fold["model"] < per_fold["naive"]).mean())
        row["qlike_model_fold_std"] = float(per_fold["model"].std())
        row["qlike_garch_fold_std"] = float(per_fold["garch"].std())
        rows.append(row)
        log.info("%s %s qlike model=%.4f garch=%.4f naive=%.4f", data.symbol, horizon,
                 row["qlike_model"], row["qlike_garch"], row["qlike_naive"])
    return rows

