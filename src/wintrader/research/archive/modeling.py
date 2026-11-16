"""Phase-3 modelling studies: model families, sequence model, regime-aware training,
nested tuning and stability-filtered feature selection.

Each study takes development data and returns ``{csv name: rows}``. Everything fitted
(models, scalers, calibrators, blend weights, hyperparameters, feature choices) is
fitted on rows strictly before the test block it is applied to.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from wintrader import metrics as M
from wintrader.config import AppConfig
from wintrader.cv import walk_forward_splits
from wintrader.features.indicators import ema
from wintrader.models.gbm import DirectionModel, QuantileModel, calibrate, quantile_columns
from wintrader.research.archive import closed_study
from wintrader.research.archive.linear import LogisticModel
from wintrader.research.archive.selection import (
    rank_features_dual,
    selection_stability,
    stable_features,
)
from wintrader.research.common import DevData, direction_row, horizon_y, walk_forward_direction
from wintrader.tracking import feature_set_hash

log = logging.getLogger(__name__)
Tables = dict[str, list[dict[str, Any]]]
PROB_MODELS = ("logistic", "lgbm_raw", "lgbm_platt", "lgbm_isotonic", "ensemble")
RULES = ("persistence", "ma_cross", "reversal")
_BLEND = ["lgbm_platt", "logistic"]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _oos_path(cfg: AppConfig, symbol: str, horizon: str) -> Path:
    return Path(cfg.data.reports_dir) / "oos" / f"{symbol.replace('/', '-')}_{horizon}.parquet"


def blend(history: pd.DataFrame, z_test: np.ndarray, test_start: int, h: int,
          min_rows: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Stacked blend of base-model logits. Weights come ONLY from earlier folds'
    out-of-fold predictions whose outcome was already known when the test block began
    (row position + horizon < test start). With too little history: plain average.
    Returns (P(up), weights or None)."""
    usable = history[(history["pos"] + h < test_start) & history["y"].notna()]
    if len(usable) < min_rows or usable["y"].nunique() < 2:
        return 1 / (1 + np.exp(-z_test.mean(axis=1))), None
    meta = LogisticRegression(C=1e6).fit(usable[_BLEND].to_numpy(), usable["y"].to_numpy())
    return meta.predict_proba(z_test)[:, 1], meta.coef_[0]


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int) -> pd.DataFrame:
    """Equal-count bins of predicted probability vs observed frequency of 'up'."""
    order = np.argsort(p, kind="stable")
    rows = [{"bin": b, "mean_predicted": float(p[idx].mean()), "observed_up": float(y[idx].mean()),
             "count": len(idx)} for b, idx in enumerate(np.array_split(order, bins)) if len(idx)]
    return pd.DataFrame(rows)


def _quantile_metrics(yr: np.ndarray, q: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    return {
        "pinball": float(np.mean([M.pinball(yr, q[:, j], t) for j, t in enumerate(quantiles)])),
        "coverage": M.coverage(yr, q[:, 0], q[:, -1]),
        "mean_width": float((q[:, -1] - q[:, 0]).mean()),
    }


# --- 1, 2, 5, 6: baselines, LightGBM, logistic, blend, calibration ---------------------
@closed_study
def models_study(data: DevData, cfg: AppConfig) -> Tables:
    quantiles, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    log_c, x, s = np.log(data.close), data.x, cfg.strategy
    fhash = feature_set_hash(x.columns)
    out: Tables = {"models_direction": [], "models_quantile": [], "reliability": [],
                   "ensemble_weights": []}
    for horizon, h in cfg.targets.horizons.items():
        y = horizon_y(data, horizon)
        parts: list[pd.DataFrame] = []
        history = pd.DataFrame(columns=["pos", *_BLEND, "y"], dtype=float)
        for i, fold in enumerate(walk_forward_splits(len(x), h, cfg.cv)):
            xf, xc, xt = x.iloc[fold.fit], x.iloc[fold.calib], x.iloc[fold.test]
            yf, yc = y.iloc[fold.fit], y.iloc[fold.calib]
            up_c_series = yc["up"]
            up_c = up_c_series.to_numpy()
            gbm = DirectionModel(cfg.model).fit(xf, yf["up"], xc, up_c_series)
            raw_c, raw_t = gbm.raw(xc), gbm.raw(xt)
            part = pd.DataFrame({
                "lgbm_raw": raw_t,
                "lgbm_platt": calibrate(raw_c, up_c, raw_t, "sigmoid"),
                "lgbm_isotonic": calibrate(raw_c, up_c, raw_t, "isotonic"),
                "logistic": LogisticModel(cfg.modeling.logistic_c, cfg.model.seed)
                .fit(xf, yf["up"], xc, up_c_series).predict(xt),
            }, index=x.index[fold.test])
            z = _logit(part[_BLEND].to_numpy())
            part["ensemble"], weights = blend(history, z, int(fold.test[0]), h,
                                              cfg.modeling.ensemble_min_rows)
            if weights is not None:
                out["ensemble_weights"].append({
                    "symbol": data.symbol, "horizon": horizon, "fold": i,
                    **{f"w_{n}": float(w) for n, w in zip(_BLEND, weights, strict=True)}})
            history = pd.concat([history, pd.DataFrame(
                {"pos": fold.test, _BLEND[0]: z[:, 0], _BLEND[1]: z[:, 1],
                 "y": y["up"].iloc[fold.test].to_numpy()})], ignore_index=True)

            part[qcols] = QuantileModel(cfg.model, quantiles).fit(
                xf, yf["ret"], xc, yc["ret"]).predict(xt)
            train = y.iloc[np.concatenate([fold.fit, fold.calib])]
            part["base_p_up"] = train["up"].mean()
            for q, col in zip(quantiles, qcols, strict=True):
                part[f"base_{col}"] = train["ret"].quantile(q)
            part["fold"] = i
            parts.append(part)
        preds = pd.concat(parts).join(y[["ret", "up"]].add_prefix("y_"))
        path = _oos_path(cfg, data.symbol, horizon)
        path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(path)

        # Rule baselines expressed as a confident P(up) so they trade through the same
        # thresholded strategy; their probability metrics are not meaningful.
        idx = preds.index
        rules = {
            "persistence": log_c.diff(h) > 0,
            "ma_cross": ema(data.close, s.ma_fast) > ema(data.close, s.ma_slow),
            "reversal": log_c.diff() < 0,
        }
        candidates = {m: preds[m] for m in PROB_MODELS}
        candidates["prior"] = preds["base_p_up"]
        candidates["random_walk"] = pd.Series(0.5, index=idx)
        candidates.update({k: v.reindex(idx).map({True: 0.6, False: 0.4}) for k, v in rules.items()})
        for name, p in candidates.items():
            row = direction_row(
                "models", name, data.symbol, horizon, h, preds.assign(p_up=p), data.close, cfg,
                {"kind": "model" if name in PROB_MODELS else "baseline", "feature_set_hash": fhash},
            )
            if name in RULES:
                row.update(auc=np.nan, brier=np.nan, log_loss=np.nan, ece=np.nan)
            out["models_direction"].append(row)

        ev = preds.dropna(subset=["y_ret"])
        yu, yr = ev["y_up"].to_numpy(), ev["y_ret"].to_numpy()
        for name in PROB_MODELS:
            table = reliability_table(yu, ev[name].to_numpy(), cfg.modeling.reliability_bins)
            out["reliability"] += table.assign(
                symbol=data.symbol, horizon=horizon, variant=name).to_dict("records")
        for name, cols in (("lgbm_quantile", qcols), ("unconditional", [f"base_{c}" for c in qcols])):
            out["models_quantile"].append({
                "step": "models_quantile", "variant": name, "symbol": data.symbol,
                "horizon": horizon, "n_oos": len(ev),
                **_quantile_metrics(yr, ev[cols].to_numpy(), quantiles)})
        best = min((r for r in out["models_direction"][-len(candidates):] if r["kind"] == "model"),
                   key=lambda r: r["brier"])
        log.info("%s %s best Brier: %s %.5f (prior %.5f)", data.symbol, horizon, best["variant"],
                 best["brier"], best["brier_prior"])
    return out


# --- 3: sequence model ------------------------------------------------------------------
@closed_study
def sequence_study(data: DevData, cfg: AppConfig) -> Tables:
    """GRU vs LightGBM on the SAME out-of-sample rows. Needs ``models_study`` to have
    stored LightGBM's predictions first."""
    from wintrader.research.archive.sequence import SequenceModel  # lazy: torch is heavy

    seq, reg = cfg.modeling.sequence, data.registry
    quantiles, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    cols = [n for g in seq.feature_groups for n in reg.names(group=g)
            if reg[n].timeframe == cfg.data.base_timeframe]
    horizons = list(cfg.targets.horizons.items())
    x = data.x[cols].to_numpy(dtype=float)
    y_all = np.column_stack([horizon_y(data, name)["ret"].to_numpy() for name, _ in horizons])
    max_h = max(h for _, h in horizons)  # purge by the longest horizon: all labels valid
    q_parts, p_parts, fold_parts, pos_parts, epochs = [], [], [], [], []
    for i, fold in enumerate(walk_forward_splits(len(x), max_h, cfg.cv)):
        model = SequenceModel(seq, quantiles, len(horizons), cfg.model.seed).fit(
            x, y_all, fold.fit, fold.calib)
        q, p = model.predict(x, fold.test)
        q_parts.append(q)
        p_parts.append(p)
        pos_parts.append(fold.test)
        fold_parts.append(np.full(len(fold.test), i))
        epochs.append(model.epochs_trained)
        log.info("%s gru fold %d trained %d epochs", data.symbol, i, model.epochs_trained)
    q_all, p_all = np.concatenate(q_parts), np.concatenate(p_parts)
    index = data.x.index[np.concatenate(pos_parts)]
    rows = []
    for j, (horizon, h) in enumerate(horizons):
        lgbm = pd.read_parquet(_oos_path(cfg, data.symbol, horizon))
        gru = pd.DataFrame(q_all[:, j, :], index=index, columns=qcols)
        gru["p_up"], gru["fold"] = p_all[:, j], np.concatenate(fold_parts)
        common = lgbm.index.intersection(gru.index)
        base = lgbm.loc[common]
        yr = base["y_ret"]
        known = yr.notna().to_numpy()
        variants = {
            "gru": (gru.loc[common, "p_up"], gru.loc[common, qcols], gru.loc[common, "fold"]),
            "lgbm": (base["lgbm_platt"], base[qcols], base["fold"]),
        }
        metrics = {}
        for name, (p, q, fold_id) in variants.items():
            frame = base[["base_p_up", "y_ret", "y_up"]].assign(p_up=p, fold=fold_id)
            row = direction_row(
                "sequence", name, data.symbol, horizon, h, frame, data.close, cfg,
                {"kind": "model" if name == "gru" else "reference",
                 "feature_set_hash": feature_set_hash(cols if name == "gru" else data.x.columns),
                 **_quantile_metrics(yr.to_numpy()[known], q.to_numpy()[known], quantiles)})
            metrics[name] = row
            rows.append(row)
        uncond = base[[f"base_{c}" for c in qcols]].to_numpy()[known]
        for row in metrics.values():
            row["pinball_unconditional"] = _quantile_metrics(
                yr.to_numpy()[known], uncond, quantiles)["pinball"]
        g, lg = metrics["gru"], metrics["lgbm"]
        g["beats_lgbm"] = bool(g["pinball"] < lg["pinball"] and g["brier"] < lg["brier"])
        g["mean_epochs"] = float(np.mean(epochs))
        log.info("%s %s gru pinball=%.5f brier=%.5f | lgbm pinball=%.5f brier=%.5f -> use gru: %s",
                 data.symbol, horizon, g["pinball"], g["brier"], lg["pinball"], lg["brier"],
                 g["beats_lgbm"])
    return {"models_sequence": rows}


# --- 4: regime-aware --------------------------------------------------------------------
def per_regime_predictions(data: DevData, y: pd.DataFrame, h: int, cfg: AppConfig) -> pd.DataFrame:
    """One model per volatility regime (trained and calibrated on that regime's rows
    only), falling back to the global model where a regime has too little data."""
    m, x = cfg.modeling, data.x
    regime = x[m.regime_feature].to_numpy()
    parts, used = [], []
    for i, fold in enumerate(walk_forward_splits(len(x), h, cfg.cv)):
        xf, xc, xt = x.iloc[fold.fit], x.iloc[fold.calib], x.iloc[fold.test]
        yf, yc = y["up"].iloc[fold.fit], y["up"].iloc[fold.calib]
        p = DirectionModel(cfg.model).fit(xf, yf, xc, yc).predict(xt)  # global fallback
        rf, rc, rt = regime[fold.fit], regime[fold.calib], regime[fold.test]
        specialised = np.zeros(len(xt), dtype=bool)
        for r in np.unique(rt[~np.isnan(rt)]):
            fit_mask, cal_mask, test_mask = rf == r, rc == r, rt == r
            if (fit_mask.sum() < m.regime_min_fit_rows or cal_mask.sum() < m.regime_min_calib_rows
                    or yf[fit_mask].nunique() < 2):
                continue
            model = DirectionModel(cfg.model).fit(xf[fit_mask], yf[fit_mask], xc[cal_mask],
                                                  yc[cal_mask])
            p[test_mask] = model.predict(xt[test_mask])
            specialised |= test_mask
        used.append(specialised.mean())
        train_up = y["up"].iloc[np.concatenate([fold.fit, fold.calib])]
        parts.append(pd.DataFrame({"p_up": p, "base_p_up": train_up.mean(), "fold": i},
                                  index=x.index[fold.test]))
    preds = pd.concat(parts).join(y[["ret", "up"]].add_prefix("y_"))
    preds.attrs["specialised_share"] = float(np.mean(used))
    return preds


@closed_study
def regime_study(data: DevData, cfg: AppConfig) -> Tables:
    rows = []
    regime_cols = set(data.registry.names(group="regime"))
    without = [c for c in data.x.columns if c not in regime_cols]
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        per_regime = per_regime_predictions(data, y, h, cfg)
        variants = {
            "no_regime_features": (walk_forward_direction(data.x[without], y, h, cfg), without,
                                   "model"),
            "regime_as_feature": (walk_forward_direction(data.x, y, h, cfg), data.x.columns,
                                  "reference"),  # identical to the all-features LightGBM
            "per_regime_models": (per_regime, data.x.columns, "model"),
        }
        for name, (preds, cols, kind) in variants.items():
            rows.append(direction_row(
                "regime", name, data.symbol, horizon, h, preds, data.close, cfg,
                {"kind": kind, "feature_set_hash": feature_set_hash(cols),
                 "specialised_share": preds.attrs.get("specialised_share", np.nan)}))
            log.info("%s %s %-20s acc=%.4f brier=%.5f sharpe=%.2f", data.symbol, horizon, name,
                     rows[-1]["acc"], rows[-1]["brier"], rows[-1]["sharpe"])
    return {"models_regime": rows}


# --- 7: nested Optuna tuning -------------------------------------------------------------
@closed_study
def tuning_study(data: DevData, cfg: AppConfig) -> Tables:
    from wintrader.research.archive.tuning import tune_lgbm  # lazy: optuna

    t, x = cfg.modeling.tuning, data.x
    rows, chosen = [], []
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        parts, params = [], dict(cfg.model.lgbm)
        for i, fold in enumerate(walk_forward_splits(len(x), h, cfg.cv)):
            if i % t.tune_every == 0:  # search sees this fold's fit rows only
                params, inner_loss = tune_lgbm(x.iloc[fold.fit], y["up"].iloc[fold.fit], h, t,
                                               cfg.model)
                chosen.append({"symbol": data.symbol, "horizon": horizon, "fold": i,
                               "inner_log_loss": inner_loss,
                               **{k: v for k, v in params.items() if k not in ("n_jobs", "verbose")}})
            model = DirectionModel(cfg.model.model_copy(update={"lgbm": params})).fit(
                x.iloc[fold.fit], y["up"].iloc[fold.fit], x.iloc[fold.calib],
                y["up"].iloc[fold.calib])
            train_up = y["up"].iloc[np.concatenate([fold.fit, fold.calib])]
            parts.append(pd.DataFrame(
                {"p_up": model.predict(x.iloc[fold.test]), "base_p_up": train_up.mean(), "fold": i},
                index=x.index[fold.test]))
        tuned = pd.concat(parts).join(y[["ret", "up"]].add_prefix("y_"))
        fhash = feature_set_hash(x.columns)
        for name, preds, kind in (("tuned", tuned, "model"),
                                  ("default", walk_forward_direction(x, y, h, cfg), "reference")):
            rows.append(direction_row("tuning", name, data.symbol, horizon, h, preds, data.close,
                                      cfg, {"kind": kind, "feature_set_hash": fhash}))
            log.info("%s %s %-8s acc=%.4f brier=%.5f log_loss=%.5f", data.symbol, horizon, name,
                     rows[-1]["acc"], rows[-1]["brier"], rows[-1]["log_loss"])
    return {"models_tuning": rows, "tuning_params": chosen}


# --- 8: SHAP + permutation, unstable features dropped ------------------------------------
@closed_study
def stable_selection_study(data: DevData, cfg: AppConfig) -> Tables:
    s = cfg.modeling.stable_selection
    rows, features = [], []
    for horizon in cfg.research.horizons:
        h = cfg.targets.horizons[horizon]
        y = horizon_y(data, horizon)
        shap_tops: list[list[str]] = []
        perms: list[pd.Series] = []
        chosen: list[list[str]] = []

        def choose(i, fold, x, up, h=h, shap_tops=shap_tops, perms=perms, chosen=chosen):
            ranked, perm = rank_features_dual(x.iloc[fold.fit], up.iloc[fold.fit], h,
                                              cfg.selection, cfg.model, s.permutation_top_k)
            shap_tops.append(ranked.top(s.top_n))
            perms.append(perm)
            # history holds this and earlier folds only, so the choice is causal
            chosen.append(stable_features(shap_tops, perms, s.min_share, s.min_features))
            return chosen[-1]

        preds = walk_forward_direction(data.x, y, h, cfg, choose)
        jaccard, _ = selection_stability(chosen)
        rows.append(direction_row(
            "stable_selection", "stable", data.symbol, horizon, h, preds, data.close, cfg,
            {"kind": "model", "n_features": float(np.mean([len(c) for c in chosen])),
             "jaccard": jaccard, "feature_set_hash": feature_set_hash(chosen[-1])}))
        n = len(shap_tops)
        perm_frame = pd.DataFrame(perms)
        shap_share = pd.Series([f for top in shap_tops for f in top]).value_counts() / n
        for f, share in shap_share.items():
            scores = perm_frame[f].dropna() if f in perm_frame else pd.Series(dtype=float)
            features.append({
                "symbol": data.symbol, "horizon": horizon, "feature": f,
                "group": data.registry[f].group, "timeframe": data.registry[f].timeframe,
                "shap_top_share": float(share),
                "perm_positive_share": float((scores > 0).sum() / n),
                "perm_mean": float(scores.mean()) if len(scores) else np.nan,
                "stable_in_last_fold": f in chosen[-1],
            })
        log.info("%s %s stable acc=%.4f brier=%.5f mean_n=%.1f jaccard=%.2f", data.symbol, horizon,
                 rows[-1]["acc"], rows[-1]["brier"], rows[-1]["n_features"], jaccard)
    return {"models_stable": rows, "top_features": features}


def plot_reliability(table: pd.DataFrame, path: Path) -> None:
    """Reliability curves: one panel per asset and horizon, one line per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    symbols, horizons = list(table["symbol"].unique()), list(table["horizon"].unique())
    fig, axes = plt.subplots(len(symbols), len(horizons), squeeze=False,
                             figsize=(3.4 * len(horizons), 3.2 * len(symbols)))
    for r, symbol in enumerate(symbols):
        for c, horizon in enumerate(horizons):
            ax = axes[r][c]
            panel = table[(table["symbol"] == symbol) & (table["horizon"] == horizon)]
            for name, g in panel.groupby("variant", sort=False):
                ax.plot(g["mean_predicted"], g["observed_up"], marker="o", ms=3, lw=1, label=name)
            lo = min(panel["mean_predicted"].min(), panel["observed_up"].min())
            hi = max(panel["mean_predicted"].max(), panel["observed_up"].max())
            ax.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=0.8)
            ax.set_title(f"{symbol} {horizon}", fontsize=9)
            ax.set_xlabel("predicted P(up)", fontsize=8)
            ax.set_ylabel("observed share up", fontsize=8)
            ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


STUDIES = {
    "models": models_study, "sequence": sequence_study, "regime": regime_study,
    "tuning": tuning_study, "stable": stable_selection_study,
}
