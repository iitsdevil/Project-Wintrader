"""Per-fold feature selection.

``rank_features`` must only ever be given a fold's training rows: the filters, the
correlation clustering, the inner model and the importance ranking are all estimated
from that data alone. Selecting features on the full sample would leak the test period
into the model through the choice of inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from wintrader.config import ModelConfig, SelectionConfig


@dataclass(frozen=True)
class SelectionResult:
    ranking: list[str]  # surviving features, most important first
    importance: pd.Series
    near_constant: list[str]
    correlated: dict[str, str]  # dropped feature -> the feature kept in its place

    def top(self, n: int) -> list[str]:
        return self.ranking[:n]


def near_constant(x: pd.DataFrame, share: float) -> list[str]:
    """Features where a single value (or NaN) fills more than ``share`` of the rows."""
    out = []
    for col in x.columns:
        counts = x[col].value_counts(dropna=False)
        if counts.empty or counts.iloc[0] / len(x) > share:
            out.append(col)
    return out


def correlation_clusters(x: pd.DataFrame, threshold: float) -> dict[str, str]:
    """Greedy leader clustering in column order: a feature is dropped if its absolute
    correlation with an already-kept feature exceeds ``threshold``. Returns
    ``{dropped: kept leader}``; every other column is a leader."""
    corr = x.corr().abs().to_numpy()
    cols = list(x.columns)
    kept: list[int] = []
    dropped: dict[str, str] = {}
    for i, col in enumerate(cols):
        leader = next((j for j in kept if corr[i, j] > threshold), None)
        if leader is None:
            kept.append(i)
        else:
            dropped[col] = cols[leader]
    return dropped


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def rank_features(
    x: pd.DataFrame, y: pd.Series, horizon: int, cfg: SelectionConfig, model_cfg: ModelConfig
) -> SelectionResult:
    """Filter and rank features using ONLY the rows given (a fold's fit slice, in time
    order). The last ``inner_validation_fraction`` of those rows, purged by ``horizon``,
    is the inner validation split on which importance is measured."""
    n_val = int(len(x) * cfg.inner_validation_fraction)
    inner_train = slice(0, len(x) - n_val - horizon)
    inner_val = slice(len(x) - n_val, len(x))
    x_tr, y_tr = x.iloc[inner_train], y.iloc[inner_train].astype(int)
    x_va, y_va = x.iloc[inner_val], y.iloc[inner_val].to_numpy()

    constant = near_constant(x_tr, cfg.constant_share)
    candidates = x_tr.drop(columns=constant)
    step = max(1, len(candidates) // cfg.correlation_max_rows)
    correlated = correlation_clusters(candidates.iloc[::step], cfg.correlation_threshold)
    cols = [c for c in candidates.columns if c not in correlated]

    clf = lgb.LGBMClassifier(**{**model_cfg.lgbm, "random_state": model_cfg.seed})
    clf.fit(x_tr[cols], y_tr)
    if cfg.method == "shap":
        # TreeSHAP contributions (exact for trees); last column is the bias term
        contrib = clf.predict(x_va[cols], pred_contrib=True)
        scores = np.abs(contrib[:, :-1]).mean(axis=0)
    else:
        rng = np.random.default_rng(model_cfg.seed)
        base = _log_loss(y_va, clf.predict_proba(x_va[cols])[:, 1])
        scores = np.zeros(len(cols))
        for j, col in enumerate(cols):
            shuffled = x_va[cols].copy()
            for _ in range(cfg.permutation_repeats):
                shuffled[col] = rng.permutation(x_va[col].to_numpy())
                scores[j] += _log_loss(y_va, clf.predict_proba(shuffled)[:, 1]) - base
            scores[j] /= cfg.permutation_repeats
    importance = pd.Series(scores, index=cols).sort_values(ascending=False, kind="stable")
    return SelectionResult(list(importance.index), importance, constant, correlated)


def selection_stability(selected_per_fold: list[list[str]]) -> tuple[float, pd.Series]:
    """(mean Jaccard overlap between consecutive folds, share of folds each feature
    was selected in)."""
    sets = [set(s) for s in selected_per_fold]
    jaccard = [len(a & b) / len(a | b) for a, b in zip(sets[:-1], sets[1:], strict=True) if a | b]
    counts = pd.Series([f for s in sets for f in s]).value_counts()
    frequency = (counts / len(sets)).sort_values(ascending=False, kind="stable")
    return (float(np.mean(jaccard)) if jaccard else float("nan")), frequency
