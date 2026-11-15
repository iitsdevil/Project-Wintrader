"""Distribution drift: Population Stability Index and Kolmogorov-Smirnov.

The reference is frozen inside the model bundle at training time (bin edges, bin
shares, a small sample), so drift is always measured against what the model was
actually trained on.

Reading the numbers: PSI < 0.1 stable, 0.1-0.25 moderate, > 0.25 shifted. Slow features
(long z-scores, weekly indicators) move with the market regime, so a single drifted
feature is normal; the alert is on the SHARE of drifted features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

_EPS = 1e-4


def bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    """Interior quantile edges of the finite values (deduplicated)."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return np.array([])
    return np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1]))


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of values per bin, with one extra last bin for missing values."""
    finite = np.isfinite(values)
    counts = np.bincount(np.searchsorted(edges, values[finite], side="right"),
                         minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, float((~finite).sum()))
    return counts / max(1.0, counts.sum())


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two share vectors over the same bins."""
    e, a = np.clip(expected, _EPS, None), np.clip(actual, _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_statistic(reference: np.ndarray, recent: np.ndarray) -> float:
    r, c = reference[np.isfinite(reference)], recent[np.isfinite(recent)]
    if len(r) < 2 or len(c) < 2:
        return float("nan")
    return float(ks_2samp(r, c).statistic)


@dataclass
class DriftReference:
    """What 'normal' looked like when the model was trained."""

    edges: dict[str, np.ndarray] = field(default_factory=dict)
    shares: dict[str, np.ndarray] = field(default_factory=dict)
    sample: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows for the KS test
    p_up_edges: np.ndarray = field(default_factory=lambda: np.array([]))
    p_up_shares: np.ndarray = field(default_factory=lambda: np.array([]))


def build_reference(x: pd.DataFrame, p_up: np.ndarray, bins: int, sample_rows: int,
                    seed: int) -> DriftReference:
    ref = DriftReference()
    for col in x.columns:
        values = x[col].to_numpy(dtype=float)
        ref.edges[col] = bin_edges(values, bins)
        ref.shares[col] = bin_shares(values, ref.edges[col])
    ref.sample = x.sample(min(sample_rows, len(x)), random_state=seed).astype("float32")
    ref.p_up_edges = bin_edges(p_up, bins)
    ref.p_up_shares = bin_shares(p_up, ref.p_up_edges)
    return ref


def feature_drift(ref: DriftReference, recent: pd.DataFrame, psi_alert: float,
                  ks_alert: float) -> pd.DataFrame:
    """PSI and KS per feature, most drifted first. ``drifted`` needs BOTH tests to
    agree, which keeps one noisy statistic from raising the alarm."""
    rows = []
    for col, edges in ref.edges.items():
        if col not in recent:
            rows.append({"feature": col, "psi": float("inf"), "ks": 1.0, "drifted": True})
            continue
        values = recent[col].to_numpy(dtype=float)
        p = psi(ref.shares[col], bin_shares(values, edges))
        k = ks_statistic(ref.sample[col].to_numpy(dtype=float), values)
        rows.append({"feature": col, "psi": p, "ks": k,
                     "drifted": bool(p > psi_alert and (np.isnan(k) or k > ks_alert))})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def prediction_drift(ref: DriftReference, p_up: np.ndarray) -> float:
    """PSI of recent P(up) against the model's P(up) on its own calibration rows."""
    if len(ref.p_up_shares) == 0 or len(p_up) == 0:
        return float("nan")
    return psi(ref.p_up_shares, bin_shares(p_up, ref.p_up_edges))
