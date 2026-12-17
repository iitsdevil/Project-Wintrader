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
    # Largest PSI that a window of the monitoring length showed INSIDE the training
    # data. Slow features (weekly indicators) take only a few values in a month, so
    # their PSI against a longer reference is large even when nothing has changed.
    baseline: dict[str, float] = field(default_factory=dict)
    lo: dict[str, float] = field(default_factory=dict)  # 0.5% / 99.5% training range
    hi: dict[str, float] = field(default_factory=dict)


def build_reference(x: pd.DataFrame, p_up: np.ndarray, bins: int, sample_rows: int,
                    seed: int, window: int = 0) -> DriftReference:
    """``window``: length of the recent window monitoring will compare with this
    reference; the reference rows are cut into windows of that length to learn each
    feature's normal window-to-reference PSI."""
    ref = DriftReference()
    starts = range(0, len(x) - window + 1, window) if 0 < window <= len(x) // 2 else []
    for col in x.columns:
        values = x[col].to_numpy(dtype=float)
        ref.edges[col] = bin_edges(values, bins)
        ref.shares[col] = bin_shares(values, ref.edges[col])
        finite = values[np.isfinite(values)]
        if len(finite):
            ref.lo[col], ref.hi[col] = (float(v) for v in np.quantile(finite, [0.005, 0.995]))
        if starts:
            ref.baseline[col] = max(
                psi(ref.shares[col], bin_shares(values[i:i + window], ref.edges[col]))
                for i in starts)
    ref.sample = x.sample(min(sample_rows, len(x)), random_state=seed).astype("float32")
    ref.p_up_edges = bin_edges(p_up, bins)
    ref.p_up_shares = bin_shares(p_up, ref.p_up_edges)
    return ref


def out_of_range_share(ref: DriftReference, col: str, values: np.ndarray) -> float:
    """Share of recent values outside the range the model saw in training."""
    finite = values[np.isfinite(values)]
    if col not in getattr(ref, "lo", {}) or len(finite) == 0:
        return 0.0
    return float(((finite < ref.lo[col]) | (finite > ref.hi[col])).mean())


def feature_drift(ref: DriftReference, recent: pd.DataFrame, psi_alert: float,
                  ks_alert: float, baseline_factor: float = 1.0,
                  max_out_of_range: float = 1.0) -> pd.DataFrame:
    """PSI, KS and out-of-range share per feature, most drifted first.

    A feature counts as drifted when either
    * PSI and KS both exceed their limits, the PSI limit being at least
      ``baseline_factor`` times what windows of the same length showed inside the
      training data (``excess`` = PSI / that limit), or
    * more than ``max_out_of_range`` of its recent values lie outside the training
      range. This catches slow features whose PSI is saturated even in normal times."""
    rows = []
    for col, edges in ref.edges.items():
        if col not in recent:
            rows.append({"feature": col, "psi": float("inf"), "ks": 1.0, "excess": float("inf"),
                         "out_of_range": 1.0, "drifted": True})
            continue
        values = recent[col].to_numpy(dtype=float)
        p = psi(ref.shares[col], bin_shares(values, edges))
        k = ks_statistic(ref.sample[col].to_numpy(dtype=float), values)
        limit = max(psi_alert, baseline_factor * getattr(ref, "baseline", {}).get(col, 0.0))
        outside = out_of_range_share(ref, col, values)
        shape = p > limit and (np.isnan(k) or k > ks_alert)
        rows.append({"feature": col, "psi": p, "ks": k, "excess": p / limit,
                     "out_of_range": outside, "drifted": bool(shape or outside > max_out_of_range)})
    out = pd.DataFrame(rows)
    return out.sort_values(["drifted", "excess"], ascending=False, ignore_index=True)


def prediction_drift(ref: DriftReference, p_up: np.ndarray) -> float:
    """PSI of recent P(up) against the model's P(up) on its own calibration rows."""
    if len(ref.p_up_shares) == 0 or len(p_up) == 0:
        return float("nan")
    return psi(ref.p_up_shares, bin_shares(p_up, ref.p_up_edges))
