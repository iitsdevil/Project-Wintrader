"""One pre-registered development-only JUP/SOL 1h leader catch-up test.

Run in the existing environment: python scripts/jup_leader_beta_audit.py
No trades, live data, holdout, selection sweep, or config changes.
JUP 2025 is a transfer fold because JUP's archived OOF ridge scores start in 2025.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from direction_audit import LOCK, ROOT, checked_rows
from pooled_calibration_60 import CONFIDENCE, REG, sigmoid

from wintrader.config import load_config
from wintrader.holdout import holdout_start

PEER = {"JUPUSDT": "SOLUSDT", "SOLUSDT": "BTCUSDT"}
HOUR = pd.Timedelta(hours=1)
W = 168


def _check_hours(index):
    if (
        not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC"
        or index.hasnans or not index.equals(index.floor("h"))
    ):
        raise ValueError("Expected exact UTC hour timestamps")


def close(pair, cfg):
    f = pq.ParquetFile(ROOT / "reports/surge" / f"{pair}-1h.parquet")
    cut = min(LOCK, holdout_start(cfg))
    idx = f.schema.names.index("origin")
    for g in range(f.num_row_groups):
        s = f.metadata.row_group(g).column(idx).statistics
        if not s or not s.has_min_max or s.null_count != 0 or s.max >= cut:
            raise ValueError("Missing time metadata or locked archive")
    d = f.read(columns=["origin", "close"]).to_pandas()
    if "origin" in d:
        d = d.set_index("origin")
    c = d.close
    _check_hours(c.index)
    if (
        c.empty or c.index.max() >= cut
        or not c.index.is_unique or not c.index.to_series().diff().iloc[1:].eq(HOUR).all()
        or not np.isfinite(c.dropna()).all() or (c.dropna() <= 0).any()
    ):
        raise ValueError("Invalid hourly close grid")
    return c


def catchup(asset, leader):
    r = np.log(asset).diff()
    p = np.log(leader.reindex(asset.index)).diff()
    old_r, old_p = r.shift(), p.shift()
    beta = (old_r.rolling(W).cov(old_p) / old_p.rolling(W).var().replace(0, np.nan)).clip(-3, 3)
    residual = beta * p - r
    prior_scale = residual.shift().rolling(W).std().replace(0, np.nan)
    return (residual / prior_scale).clip(-5, 5)


def inputs(pair, prices, cfg):
    f = checked_rows(ROOT / "reports/direction" / f"scored-{pair}-1h.parquet", "1h", cfg)
    _check_hours(f.index)
    _check_hours(pd.DatetimeIndex(f.target))
    c = prices[pair]
    actual = (c.shift(-1) / c - 1).reindex(f.index)
    if not np.allclose(f.ret, actual, atol=1e-12, rtol=0):
        raise ValueError("Archive return mismatch")
    x = catchup(c, prices[PEER[pair]]).reindex(f.index)
    return f.assign(pair=pair, x=x).dropna(subset=["x"])


def fitted(train, test, cols):
    y = train.ret.gt(0).to_numpy(dtype=float)
    x = train[list(cols)].to_numpy()
    w = 1.0 / train.groupby("pair").score.transform("size").to_numpy(dtype=float)
    w /= w.sum()
    prior = float(np.dot(w, y))
    if not 0 < prior < 1:
        raise ValueError("Prior sample has one class")
    center = (w[:, None] * x).sum(axis=0)
    scale = np.maximum(np.sqrt((w[:, None] * (x - center)**2).sum(axis=0)), 1e-12)
    X = np.column_stack((np.ones(len(x)), (x - center) / scale))
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(prior / (1 - prior))
    penalty = np.diag([0.0] + [REG] * len(cols))
    for _ in range(50):
        p = sigmoid(X @ beta)
        v = w * p * (1 - p)
        step = np.linalg.solve(
            X.T @ (v[:, None] * X) + penalty, X.T @ (w * (p - y)) + penalty @ beta,
        )
        beta -= step
        if abs(step).max() < 1e-10:
            z = (test[list(cols)].to_numpy() - center) / scale
            return sigmoid(beta[0] + z @ beta[1:]), prior
    raise ValueError("Failed to converge")


def selected(p):
    return np.where(p >= CONFIDENCE, 1, np.where(p <= 0.40, -1, 0))


def metrics(f):
    n = int(f.calls.sum())
    m = int(f.base_calls.sum())
    return dict(
        rows=len(f),
        days=int(f.index.normalize().nunique()),
        calls=n,
        call_days=int(f.index[f.calls].normalize().nunique()),
        coverage=n/len(f),
        accuracy=float(f.hits.sum()/n) if n else None,
        right=int(f.hits.sum()),
        flat_on_calls=int(f.flat.sum()),
        raw_right_on_same_calls=int(f.raw_hits.sum()),
        prior_right_on_same_calls=int(f.prior_hits.sum()),
        nested_right_on_same_calls=int(f.nested_hits.sum()),
        nested_own_calls=m,
        nested_own_accuracy=float(f.nested_own_hits.sum()/m) if m else None,
        brier=float(f.brier.mean()),
        nested_brier=float(f.nested_brier.mean()),
        prior_brier=float(f.prior_brier.mean()),
        logloss=float(f.logloss.mean()),
        nested_logloss=float(f.nested_logloss.mean()),
        prior_logloss=float(f.prior_logloss.mean()),
    )


def assess(f):
    rng = np.random.default_rng(906)
    d = f.index.normalize()
    monday = d - pd.to_timedelta(d.day_of_week, unit="D")
    totals = np.zeros((4000, 6), dtype=float)
    for _, g in f.groupby(f.index.year):
        idx = monday[f.index.year == g.index.year[0]]
        cols = g[["hits", "calls", "nested_hits"]].copy()
        cols["brier_gain"] = g.nested_brier - g.brier
        cols["log_gain"] = g.nested_logloss - g.logloss
        cols["n"] = 1
        xs = cols.groupby(idx).sum()
        weeks = pd.date_range(xs.index.min(), xs.index.max(), freq="7D")
        values = xs.reindex(weeks).fillna(0).to_numpy()
        draws = rng.multinomial(len(weeks), [1 / len(weeks)] * len(weeks), size=4000)
        totals += draws @ values
    hit, calls, base, brier, log, n = totals.T
    if (n <= 0).any():
        raise ValueError("Insufficient week support")
    brier_bounds = np.quantile(brier/n, [0.025, 0.975]).tolist()
    log_bounds = np.quantile(log/n, [0.025, 0.975]).tolist()
    rate = np.quantile(hit/calls, [0.025, 0.975]).tolist() if (calls > 0).all() else None
    same_calls = (
        np.quantile((hit-base)/calls, [0.025, 0.975]).tolist() if (calls > 0).all() else None
    )
    return dict(
        accuracy_ci95=rate, gain_same_calls_ci95=same_calls,
        brier_gain_ci95=brier_bounds, logloss_gain_ci95=log_bounds,
    )


def annual_split(f, year):
    """Only labels resolved strictly inside their own annual fold can be scored."""
    start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
    end = start + pd.DateOffset(years=1)
    train = f[(f.index >= start - pd.DateOffset(years=1)) & (f.target < start)]
    test = f[(f.index >= start) & (f.index < end) & (f.target < end)]
    return train, test


def evaluate(f):
    outputs = []
    for y in (2025, 2026):
        train, test = annual_split(f, y)
        test = test.copy()
        print(f"{y}: fit on {len(train):,} rows. Assets: {sorted(set(train.pair))}.", flush=True)
        p, prior = fitted(train, test, ("score", "x"))
        base, _ = fitted(train, test, ("score",))
        c, b = selected(p), selected(base)
        truth = np.sign(test.ret.to_numpy())
        yp = truth > 0
        raw = np.where(test.score.to_numpy() > 0, 1, -1)
        base_sign = np.where(base > 0.5, 1, -1)
        prior_sign = 1 if prior > 0.5 else -1
        test["calls"] = c != 0
        test["base_calls"] = b != 0
        test["hits"] = (c != 0) & (c == truth)
        test["nested_own_hits"] = (b != 0) & (b == truth)
        test["nested_hits"] = (c != 0) & (base_sign == truth)
        test["prior_hits"] = (c != 0) & (prior_sign == truth)
        test["raw_hits"] = (c != 0) & (raw == truth)
        test["flat"] = (c != 0) & (truth == 0)
        test["brier"] = (p - yp)**2
        test["nested_brier"] = (base - yp)**2
        test["prior_brier"] = (prior - yp)**2
        test["logloss"] = -np.log(np.where(yp, p, 1-p))
        test["nested_logloss"] = -np.log(np.where(yp, base, 1-base))
        test["prior_logloss"] = -np.log(np.where(yp, prior, 1-prior))
        outputs.append(test)
    return pd.concat(outputs).sort_index()


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    prices = {pair: close(pair, cfg) for pair in sorted(set(PEER) | set(PEER.values()))}
    f = evaluate(pd.concat([inputs(pair, prices, cfg) for pair in PEER]))
    by_pair = {pair: metrics(g) | assess(g) for pair, g in f.groupby("pair")}
    j = by_pair["JUPUSDT"]
    j["gates"] = dict(
        minimum_coverage=j["coverage"] >= 0.05 and j["calls"] >= 200 and j["call_days"] >= 24,
        accuracy_60=j["accuracy_ci95"] is not None and j["accuracy_ci95"][0] >= 0.60,
        beats_nested_on_proper_scores=j["brier_gain_ci95"][0] > 0 and j["logloss_gain_ci95"][0] > 0,
    )
    j["status"] = (
        "passes_development_screen" if all(j["gates"].values()) else "fails_development_screen"
    )
    focal = f[f.pair == "JUPUSDT"]
    j["by_year"] = {str(y): metrics(g) for y, g in focal.groupby(focal.index.year)}
    print(json.dumps(by_pair, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
