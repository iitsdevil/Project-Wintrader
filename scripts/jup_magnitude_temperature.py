"""One walk-forward JUP magnitude-probability calibration, development only.

Use the pre-lock moves-2 vectors without changing any forecast or trading rule:
    python scripts/jup_magnitude_temperature.py

Fit one positive temperature scale pooled, equal weight across 5m/15m/1h,
on the immediately preceding complete quarter. It preserves top-class
direction/magnitude calls. It is not a new binary direction predictor.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from jup_moves_reliability import BASE, CLASSES, HORIZONS, LOCK, ROOT, START, _week, validated

from wintrader.config import load_config
from wintrader.holdout import holdout_start

TRAIN_START = pd.Timestamp("2024-10-01", tz="UTC")
LOW, HIGH = 0.25, 4.0


def source(h, cut):
    src = pq.ParquetFile(ROOT / "reports/moves" / f"moves-2-JUPUSDT-{h}.parquet")
    for g in range(src.num_row_groups):
        for name in ("origin", "target"):
            s = src.metadata.row_group(g).column(src.schema.names.index(name)).statistics
            if not s or not s.has_min_max or s.null_count != 0 or s.max >= cut:
                raise ValueError("Missing verified development clock")
    f = src.read(columns=["origin", "target", "return", "observed", *CLASSES, *BASE]).to_pandas()
    if "origin" in f:
        f = f.set_index("origin")
    return validated(f, h, cut).loc[lambda a: a.index >= TRAIN_START]


def split(f, boundary, stop):
    prior = boundary - pd.DateOffset(months=3)
    train = f[(f.index >= prior) & (f.target < boundary)]
    test = f[(f.index >= boundary) & (f.target < stop)]
    return train, test


def probabilities(logs, scale):
    score = scale * logs
    weights = np.exp(score - score.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def fit_scale(training):
    arrays = []
    for f in training:
        z = np.log(np.clip(f[CLASSES].to_numpy(dtype=float), 1e-12, 1))
        y = f.observed.to_numpy(dtype=int)
        arrays.append((z, z[np.arange(len(f)), y]))

    def gradient(scale):
        return np.mean([
            np.mean((probabilities(z, scale)*z).sum(axis=1)-actual) for z, actual in arrays
        ])

    lo, hi = LOW, HIGH
    if gradient(lo) >= 0:
        return lo
    if gradient(hi) <= 0:
        return hi
    for _ in range(45):
        mid = (lo + hi) / 2
        if gradient(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def evaluate(f, scale):
    raw, base = (f[cols].to_numpy(dtype=float) for cols in (CLASSES, BASE))
    p = probabilities(np.log(np.clip(raw, 1e-12, 1)), scale)
    if not np.array_equal(raw.argmax(axis=1), p.argmax(axis=1)):
        raise ValueError("Temperature unexpectedly changed a top-class call")
    truth = f.observed.to_numpy(dtype=int)
    row = np.arange(len(f))
    y = np.eye(3)[truth]
    loss = [((x-y)**2).sum(axis=1) for x in (p, raw, base)]
    log = [-np.log(np.clip(x[row, truth], 1e-12, 1)) for x in (p, raw, base)]
    return pd.DataFrame(
        dict(
            n=1, brier=loss[0], raw_brier=loss[1], prior_brier=loss[2],
            log=log[0], raw_log=log[1], prior_log=log[2],
            brier_gain=loss[1]-loss[0], log_gain=log[1]-log[0],
        ), index=f.index,
    )


def totals(f):
    values = f.mean().drop("n").to_dict()
    return dict(rows=len(f), **values)


def paired_intervals(trials, cut):
    grid = pd.date_range(_week(START), _week(cut - pd.Timedelta(seconds=1)), freq="7D")
    per = [
        f[["n", "brier_gain", "log_gain"]].groupby(_week(f.index)).sum()
        .reindex(grid, fill_value=0).to_numpy(dtype=float)
        for f in trials.values()
    ]
    matrix = np.stack(per, axis=1)
    draws = np.random.default_rng(54).multinomial(
        len(grid), [1/len(grid)]*len(grid), size=10_000,
    )
    x = np.einsum("bw,wcm->bcm", draws, matrix)
    if (x[:, :, 0] <= 0).any():
        raise ValueError("Insufficient common UTC week support")
    boot = (x[:, :, 1:] / x[:, :, :1]).mean(axis=1)
    return dict(zip(
        ("brier_gain", "log_gain"), np.quantile(boot, [0.025, 0.975], axis=0).T.tolist(), strict=True,
    ))


def adequate(train, test, boundary, stop, step):
    prior = boundary - pd.DateOffset(months=3)
    fit_total = (boundary-prior).total_seconds()/step - 1
    test_total = (stop-boundary).total_seconds()/step - 1
    return (
        len(train) >= max(1000, 0.85*fit_total) and len(test) >= 0.85*test_total
        and all(train.observed.eq(k).sum() >= 100 for k in range(3))
    )


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    cut = min(LOCK, holdout_start(cfg))
    sources = {h: source(h, cut) for h in HORIZONS}
    trails = {h: [] for h in HORIZONS}
    folds = {}
    boundaries = pd.date_range(START, cut, inclusive="left", freq="QS")
    for boundary in boundaries:
        stop = min(boundary + pd.DateOffset(months=3), cut)
        parts = {h: split(s, boundary, stop) for h, s in sources.items()}
        if not all(adequate(*parts[h], boundary, stop, step) for h, step in HORIZONS.items()):
            raise ValueError(f"Insufficient calibration/assessment support in {boundary.date()}")
        scale = fit_scale([a for a, _ in parts.values()])
        report = dict(
            inverse_temperature=scale, fit_rows={h: len(a) for h, (a, _) in parts.items()}
        )
        for h, (_, test) in parts.items():
            result = evaluate(test, scale)
            report[h] = totals(result)
            trails[h].append(result)
        folds[str(boundary.date())] = report
    combined = {h: pd.concat(v) for h, v in trails.items()}
    by_horizon = {h: totals(f) for h, f in combined.items()}
    ci = paired_intervals(combined, cut)
    good = (
        ci["log_gain"][0] > 0
        and all(t["brier_gain"] >= 0 for t in by_horizon.values())
    )
    print(json.dumps(dict(
        status="passes_development_screen" if good else "does_not_pass_development_screen",
        warning="Previously examined development data; not a prospective or live performance claim.",
        metrics="Positive gains favor temperature over unchanged blend. CI equally weights horizons.",
        by_horizon=by_horizon, equal_horizon_week_ci95=ci, folds=folds,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
