"""Per-fold feature selection.

The ranking functions must only ever be given a fold's training rows: the filters, the
correlation clustering, the inner model and the importance scores are all estimated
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


@dataclass
class _Inner:
    clf: lgb.LGBMClassifier
    cols: list[str]
    x_val: pd.DataFrame
    y_val: np.ndarray
    constant: list[str]
    correlated: dict[str, str]


def _inner_fit(x: pd.DataFrame, y: pd.Series, horizon: int, cfg: SelectionConfig,
               model_cfg: ModelConfig) -> _Inner:
    """Filter, then fit one model on the inner-training part of the given rows. The
    last ``inner_validation_fraction`` (purged by ``horizon``) is kept for scoring."""
    n_val = int(len(x) * cfg.inner_validation_fraction)
    inner_train = slice(0, len(x) - n_val - horizon)
    inner_val = slice(len(x) - n_val, len(x))
    x_tr, y_tr = x.iloc[inner_train], y.iloc[inner_train].astype(int)

    constant = near_constant(x_tr, cfg.constant_share)
    candidates = x_tr.drop(columns=constant)
    step = max(1, len(candidates) // cfg.correlation_max_rows)
    correlated = correlation_clusters(candidates.iloc[::step], cfg.correlation_threshold)
    cols = [c for c in candidates.columns if c not in correlated]
    clf = lgb.LGBMClassifier(**{**model_cfg.lgbm, "random_state": model_cfg.seed})
    clf.fit(x_tr[cols], y_tr)
    return _Inner(clf, cols, x.iloc[inner_val][cols], y.iloc[inner_val].to_numpy(),
                  constant, correlated)


def _shap_scores(inner: _Inner) -> pd.Series:
    """Mean |TreeSHAP contribution| on the inner validation rows (exact for trees)."""
    contrib = inner.clf.predict(inner.x_val, pred_contrib=True)
    return pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=inner.cols)


def _permutation_scores(inner: _Inner, features: list[str], repeats: int, seed: int) -> pd.Series:
    """Increase in validation log loss when a feature is shuffled. Positive = the model
    genuinely relies on it out of sample; ~0 or negative = it does not help."""
    rng = np.random.default_rng(seed)
    base = _log_loss(inner.y_val, inner.clf.predict_proba(inner.x_val)[:, 1])
    scores = {}
    for col in features:
        shuffled = inner.x_val.copy()
        total = 0.0
        for _ in range(repeats):
            shuffled[col] = rng.permutation(inner.x_val[col].to_numpy())
            total += _log_loss(inner.y_val, inner.clf.predict_proba(shuffled)[:, 1]) - base
        scores[col] = total / repeats
    return pd.Series(scores, dtype=float)


def _result(scores: pd.Series, inner: _Inner) -> SelectionResult:
    importance = scores.sort_values(ascending=False, kind="stable")
    return SelectionResult(list(importance.index), importance, inner.constant, inner.correlated)


def rank_features(
    x: pd.DataFrame, y: pd.Series, horizon: int, cfg: SelectionConfig, model_cfg: ModelConfig
) -> SelectionResult:
    """Filter and rank features using ONLY the rows given (a fold's fit slice, in time
    order), by ``cfg.method`` (``shap`` or ``permutation``)."""
    inner = _inner_fit(x, y, horizon, cfg, model_cfg)
    if cfg.method == "shap":
        return _result(_shap_scores(inner), inner)
    return _result(
        _permutation_scores(inner, inner.cols, cfg.permutation_repeats, model_cfg.seed), inner
    )


def rank_features_dual(
    x: pd.DataFrame, y: pd.Series, horizon: int, cfg: SelectionConfig, model_cfg: ModelConfig,
    permutation_top_k: int,
) -> tuple[SelectionResult, pd.Series]:
    """SHAP ranking of all surviving features, plus permutation importance for the
    SHAP top ``permutation_top_k`` (the expensive check is spent on the shortlist)."""
    inner = _inner_fit(x, y, horizon, cfg, model_cfg)
    shap = _result(_shap_scores(inner), inner)
    perm = _permutation_scores(inner, shap.top(permutation_top_k), cfg.permutation_repeats,
                               model_cfg.seed)
    return shap, perm


def stable_features(
    shap_tops: list[list[str]], perm_scores: list[pd.Series], min_share: float, min_features: int
) -> list[str]:
    """Features that were in the SHAP top-N AND had positive permutation importance in at
    least ``min_share`` of the folds seen SO FAR (the lists hold the current and earlier
    folds only, so the choice never uses later data). Falls back to the current fold's
    SHAP top-N when too few features qualify."""
    n = len(shap_tops)
    counts: dict[str, int] = {}
    for top, perm in zip(shap_tops, perm_scores, strict=True):
        helpful = set(perm[perm > 0].index)
        for f in top:
            if f in helpful:
                counts[f] = counts.get(f, 0) + 1
    stable = [f for f in shap_tops[-1] if counts.get(f, 0) / n >= min_share]
    stable += [f for f, c in counts.items() if c / n >= min_share and f not in stable]
    return stable if len(stable) >= min_features else list(shap_tops[-1])


def selection_stability(selected_per_fold: list[list[str]]) -> tuple[float, pd.Series]:
    """(mean Jaccard overlap between consecutive folds, share of folds each feature
    was selected in)."""
    sets = [set(s) for s in selected_per_fold]
    jaccard = [len(a & b) / len(a | b) for a, b in zip(sets[:-1], sets[1:], strict=True) if a | b]
    counts = pd.Series([f for s in sets for f in s]).value_counts()
    frequency = (counts / len(sets)).sort_values(ascending=False, kind="stable")
    return (float(np.mean(jaccard)) if jaccard else float("nan")), frequency
