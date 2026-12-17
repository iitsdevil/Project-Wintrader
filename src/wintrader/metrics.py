"""Forecast-quality metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

_EPS = 1e-12


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p > 0.5) == (y > 0.5)))


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Mean of the hit rates on up bars and on down bars. A forecast that always says
    'up' scores 0.5 here however lopsided the sample is."""
    up, pred = y > 0.5, p > 0.5
    if up.all() or not up.any():
        return float("nan")
    return float((pred[up].mean() + (~pred[~up]).mean()) / 2)


def f1(y: np.ndarray, p: np.ndarray) -> float:
    """F1 of the 'up' class at the 0.5 threshold; 0 when 'up' is never predicted."""
    up, pred = y > 0.5, p > 0.5
    tp = float((up & pred).sum())
    denom = 2 * tp + float((~up & pred).sum()) + float((up & ~pred).sum())
    return 2 * tp / denom if denom else 0.0


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y - pred)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean |observed frequency - predicted probability| over equal-count bins."""
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) * abs(y[chunk].mean() - p[chunk].mean())
    return float(total / len(p))


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def qlike(vol_true: np.ndarray, vol_pred: np.ndarray) -> float:
    """QLIKE loss on variances; robust standard for ranking volatility forecasts."""
    ratio = (vol_true**2 + _EPS) / (vol_pred**2 + _EPS)
    return float(np.mean(ratio - np.log(ratio) - 1))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Sharpe ratio the best of ``n_trials`` skill-less strategies is expected to show
    (Bailey & Lopez de Prado, 2014). Same per-period units as the inputs."""
    if n_trials < 2:
        return 0.0
    gamma = 0.5772156649015329  # Euler-Mascheroni
    return float(np.sqrt(sharpe_variance) * (
        (1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    ))


def deflated_sharpe(
    sharpe: float, n_obs: int, skew: float, kurtosis: float, n_trials: int, sharpe_variance: float
) -> float:
    """Deflated Sharpe Ratio: probability that the true Sharpe is above what selection
    among ``n_trials`` variants would produce by luck alone, allowing for non-normal
    returns. ``sharpe`` and ``sharpe_variance`` are per period (NOT annualised);
    ``kurtosis`` is the raw (non-excess) value. Values near 1 are convincing, ~0.5 or
    below means indistinguishable from the best of N random tries."""
    benchmark = expected_max_sharpe(n_trials, sharpe_variance)
    denom = np.sqrt(max(1e-12, 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2))
    return float(norm.cdf((sharpe - benchmark) * np.sqrt(n_obs - 1) / denom))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - pred) ** 2)))
