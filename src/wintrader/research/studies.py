"""The research studies. Each returns/saves tidy rows; none can see the holdout."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from wintrader import metrics as M
from wintrader.backtest import overlap_position, run_backtest
from wintrader.config import AppConfig
from wintrader.cv import walk_forward_splits
from wintrader.features.selection import rank_features, selection_stability
from wintrader.models.gbm import DeadZoneModel, VolModel
from wintrader.research.common import (
    DevData,
    baseline_rows,
    direction_row,
    horizon_y,
    strategy_stats,
    traded_stats,
    walk_forward_direction,
)
from wintrader.targets import dead_zone_labels, horizon_width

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


# --- step 3: per-fold feature selection -----------------------------------------------
def selection_study(data: DevData, cfg: AppConfig) -> tuple[list[dict], list[dict]]:
    """Rank features inside each fold's fit rows, then train on the top N for each N.
    Returns (variant rows, stability rows)."""
    rows: list[dict] = []
    stability: list[dict] = []
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        cache: dict[int, Any] = {}

        def ranked(i: int, fold, x: pd.DataFrame, up: pd.Series, h=h, cache=cache):
            if i not in cache:  # the ranking is shared by all N; it sees fit rows only
                cache[i] = rank_features(x.iloc[fold.fit], up.iloc[fold.fit], h,
                                         cfg.selection, cfg.model)
            return cache[i]

        for n in cfg.selection.top_n:
            preds = walk_forward_direction(
                data.x, y, h, cfg, lambda i, fold, x, up, n=n: ranked(i, fold, x, up).top(n)
            )
            chosen = [cache[i].top(n) for i in sorted(cache)]
            jaccard, freq = selection_stability(chosen)
            rows.append(direction_row(
                "selection", f"top{n}", data.symbol, horizon, h, preds, data.close, cfg,
                {"n_features": n, "jaccard": jaccard,
                 "always_selected": int((freq == 1.0).sum()),
                 "ever_selected": len(freq),
                 "dropped_constant": float(np.mean([len(c.near_constant) for c in cache.values()])),
                 "dropped_correlated": float(np.mean([len(c.correlated) for c in cache.values()]))},
            ))
            mean_rank = pd.DataFrame(
                {i: pd.Series(range(len(c.ranking)), index=c.ranking) for i, c in cache.items()}
            ).mean(axis=1)
            stability += [
                {"symbol": data.symbol, "horizon": horizon, "top_n": n, "feature": f,
                 "group": data.registry[f].group, "share_of_folds": share,
                 "mean_rank": float(mean_rank[f])}
                for f, share in freq.items()
            ]
            log.info("%s %s top%d acc=%.4f jaccard=%.2f", data.symbol, horizon, n,
                     rows[-1]["acc"], jaccard)
    return rows, stability


# --- step 4: feature-group ablation ---------------------------------------------------
def ablation_configs(data: DevData, cfg: AppConfig) -> dict[str, list[str]]:
    """base (price/returns on the base timeframe) -> base + one group -> everything."""
    reg, base_tf = data.registry, cfg.data.base_timeframe
    base = [n for g in cfg.research.ablation_base for n in reg.names(group=g)
            if reg[n].timeframe == base_tf]
    configs = {"base": base}
    for group in cfg.features.groups:
        extra = [n for n in reg.names(group=group) if n not in base]
        if extra:
            configs[f"base+{group}"] = base + extra
    configs["all"] = list(data.x.columns)
    return configs


def ablation_study(data: DevData, cfg: AppConfig) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    baselines: list[dict] = []
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        for name, cols in ablation_configs(data, cfg).items():
            preds = walk_forward_direction(data.x[cols], y, h, cfg)
            rows.append(direction_row("ablation", name, data.symbol, horizon, h, preds,
                                      data.close, cfg, {"n_features": len(cols)}))
            log.info("%s %s %-22s n=%3d acc=%.4f sharpe=%.2f", data.symbol, horizon, name,
                     len(cols), rows[-1]["acc"], rows[-1]["sharpe"])
        baselines += baseline_rows(data.symbol, horizon, h, preds, data.close, cfg)
    return rows, baselines


# --- step 5: dead-zone labels, calibrated, traded above a validated threshold -----------
def trade_signal(probs: pd.DataFrame, threshold: float | None, allow_short: bool) -> pd.Series:
    """+1 when calibrated P(up) >= threshold and beats P(down); -1 for the mirror case;
    0 otherwise. ``threshold=None`` means "do not trade"."""
    signal = pd.Series(0.0, index=probs.index)
    if threshold is None:
        return signal
    signal[(probs["p_up"] >= threshold) & (probs["p_up"] > probs["p_down"])] = 1.0
    if allow_short:
        signal[(probs["p_down"] >= threshold) & (probs["p_down"] > probs["p_up"])] = -1.0
    return signal


def choose_threshold(probs: pd.DataFrame, close: pd.Series, h: int, cfg: AppConfig) -> float | None:
    """Threshold with the highest after-cost PnL on validation bars. Not trading (PnL 0)
    is always a candidate, so a threshold is only chosen if it made money there."""
    best, best_pnl = None, 0.0
    for tau in cfg.research.trade_thresholds:
        position = overlap_position(trade_signal(probs, tau, cfg.strategy.allow_short), h)
        pnl = float(run_backtest(position, close, cfg.costs, cfg.evaluation.bars_per_year,
                                 cfg.strategy.execution_lag_bars).net.sum())
        if pnl > best_pnl:
            best, best_pnl = tau, pnl
    return best


def deadzone_study(data: DevData, cfg: AppConfig) -> list[dict]:
    rows = []
    log_c = np.log(data.close)
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        ret = (log_c.shift(-h) - log_c).reindex(data.x.index)
        width = horizon_width(data.ohlcv, cfg.targets.atr_window, h).reindex(data.x.index)
        for k in cfg.research.dead_zone_k:
            labels = dead_zone_labels(ret, width, k)
            past: list[pd.DataFrame] = []  # earlier folds' out-of-sample probabilities
            signals, thresholds, losses = [], [], []
            for fold in walk_forward_splits(len(data.x), h, cfg.cv):
                x = data.x
                model = DeadZoneModel(cfg.model).fit(
                    x.iloc[fold.fit], labels.iloc[fold.fit], x.iloc[fold.calib],
                    labels.iloc[fold.calib],
                )
                probs = model.predict(x.iloc[fold.test])
                # Threshold from validation data strictly before this test block: earlier
                # folds' out-of-sample predictions, or (first fold only) its own
                # calibration slice.
                validation = pd.concat(past) if past else model.predict(x.iloc[fold.calib])
                tau = choose_threshold(validation, data.close, h, cfg)
                thresholds.append(tau)
                signals.append(trade_signal(probs, tau, cfg.strategy.allow_short))
                past.append(probs)
                train = labels.iloc[np.concatenate([fold.fit, fold.calib])]
                prior = train.value_counts(normalize=True).reindex([-1.0, 0.0, 1.0]).fillna(1e-6)
                y_test = labels.iloc[fold.test].dropna()
                p_true = probs.loc[y_test.index].to_numpy()[
                    np.arange(len(y_test)), (y_test.to_numpy() + 1).astype(int)]
                losses.append((
                    -np.log(np.clip(p_true, 1e-6, 1)).sum(),
                    -np.log(prior.loc[y_test.to_numpy()].to_numpy()).sum(), len(y_test),
                ))
            signal = pd.concat(signals)
            fold_id = pd.concat(
                [pd.Series(i, index=s.index) for i, s in enumerate(signals)])
            ll, ll_prior, n = (sum(v) for v in zip(*losses, strict=True))
            used = [t for t in thresholds if t is not None]
            rows.append({
                "step": "deadzone", "variant": f"k={k:g}", "symbol": data.symbol,
                "horizon": horizon, "k": k, "n_oos": n, "folds": len(thresholds),
                "neutral_share": float((labels == 0).mean()),
                "logloss": ll / n, "logloss_prior": ll_prior / n,
                "folds_trading": len(used) / len(thresholds),
                "median_threshold": float(np.median(used)) if used else float("nan"),
                **traded_stats(signal, ret.reindex(signal.index)),
                **strategy_stats(overlap_position(signal, h), data.close, cfg, fold_id),
            })
            r = rows[-1]
            log.info("%s %s k=%g coverage=%.3f hit=%.3f ret=%.3f sharpe=%.2f trading folds=%.2f",
                     data.symbol, horizon, k, r["coverage"], r["hit_rate"], r["total_return"],
                     r["sharpe"], r["folds_trading"])
    return rows


# --- order flow: does taker buy/sell volume add forecasting skill? -----------------------
def _fold_brier(preds: pd.DataFrame) -> pd.Series:
    ev = preds.dropna(subset=["y_ret"])
    return ev.groupby("fold").apply(
        lambda g: M.brier(g["y_up"].to_numpy(), g["p_up"].to_numpy()))


def orderflow_study(data: DevData, cfg: AppConfig) -> list[dict]:
    """The direction model with every feature, with and without the order-flow group,
    on identical folds. ``data`` must be built with the group switched on.

    Decision rule, fixed before the first run: the group is switched on by default only
    if it lowers the Brier score in at least 8 of the 9 asset/horizon cells. The row
    without order flow repeats a model already counted (``kind=reference``)."""
    flow = data.registry.names(group="orderflow")
    if not flow:
        raise ValueError("no order-flow features: ingest taker_flow and enable the group")
    rest = [c for c in data.x.columns if c not in flow]
    rows = []
    for horizon in cfg.research.orderflow_horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        without = walk_forward_direction(data.x[rest], y, h, cfg)
        with_flow = walk_forward_direction(data.x, y, h, cfg)
        delta = (_fold_brier(with_flow) - _fold_brier(without)).dropna()
        se = float(delta.std() / np.sqrt(len(delta))) if len(delta) > 1 else float("nan")
        paired = {"brier_delta_fold_mean": float(delta.mean()),
                  "brier_delta_fold_t": float(delta.mean() / se) if se and se > 0 else 0.0,
                  "folds_improved": float((delta < 0).mean())}
        rows.append(direction_row("orderflow", "all", data.symbol, horizon, h, without,
                                  data.close, cfg, {"kind": "reference", "n_features": len(rest)}))
        rows.append(direction_row("orderflow", "all+orderflow", data.symbol, horizon, h, with_flow,
                                  data.close, cfg,
                                  {"kind": "model", "n_features": len(data.x.columns), **paired}))
        log.info("%s %s brier %.5f -> %.5f with order flow (folds improved %.2f, t=%.2f)",
                 data.symbol, horizon, rows[-2]["brier"], rows[-1]["brier"],
                 paired["folds_improved"], paired["brier_delta_fold_t"])
    return rows


# --- step 6: volatility model vs GARCH(1,1) -------------------------------------------
def garch_params(returns: np.ndarray, scale: float) -> tuple[float, float, float]:
    """Fit a zero-mean GARCH(1,1) by maximum likelihood; (omega, alpha, beta) in the
    units of ``returns * scale``."""
    from arch import arch_model  # lazy: only this study needs it

    fit = arch_model(returns * scale, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(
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

