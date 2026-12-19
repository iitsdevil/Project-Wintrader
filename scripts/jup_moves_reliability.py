"""Passive JUP moves-2 reliability audit, strictly on saved development forecasts.

From the checkout: python scripts/jup_moves_reliability.py
Three-way meaning: close down >=0.5%, inside, close up >=0.5%. This is
not the binary strict-sign model or the forecast interval. No network,
parameter fits, threshold sweeps, live data, or writes.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from direction_audit import LOCK, ROOT

from wintrader.config import load_config
from wintrader.holdout import holdout_start

START = pd.Timestamp("2025-01-01", tz="UTC")
HORIZONS = {"5m": 300, "15m": 900, "1h": 3600}
CLASSES = ["down", "inside", "up"]
BASE = ["base_" + k for k in CLASSES]
TAIL_BINS = (0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0)
MIN_WEEKS = 8
DRAWS = 6000


def load(h, cut):
    path = ROOT / "reports/moves" / f"moves-2-JUPUSDT-{h}.parquet"
    src = pq.ParquetFile(path)
    # Refuse locked time metadata before opening probability or outcome columns.
    for g in range(src.num_row_groups):
        for col in ("origin", "target"):
            s = src.metadata.row_group(g).column(src.schema.names.index(col)).statistics
            if not s or not s.has_min_max or s.null_count != 0 or s.max >= cut:
                raise ValueError("Missing pre-lock clock proof")
    columns = ["origin", "target", "observed", "return", *CLASSES, *BASE]
    f = src.read(columns=columns).to_pandas()
    if "origin" in f:
        f = f.set_index("origin")
    return validated(f, h, cut).loc[lambda a: a.index >= START]


def validated(f, h, cut):
    t = pd.DatetimeIndex(f.target)
    if (
        f.empty or str(f.index.tz) != "UTC" or str(t.tz) != "UTC"
        or f.index.hasnans or t.hasnans or not f.index.is_unique
        or not f.index.is_monotonic_increasing or t.max() >= cut
        or not f.index.equals(f.index.floor(f"{HORIZONS[h]}s"))
        or not (t == f.index + pd.Timedelta(seconds=HORIZONS[h])).all()
    ):
        raise ValueError("Unexpected forecast clock")
    for keys in (CLASSES, BASE):
        p = f[keys].to_numpy(dtype=float)
        if (
            not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-9, rtol=0)
        ):
            raise ValueError("Invalid or unmatched probability vectors")
    r = f["return"].to_numpy(dtype=float).round(12)
    truth = 1 + (r >= 0.005).astype(int) - (r <= -0.005).astype(int)
    if not np.isfinite(r).all() or not np.array_equal(f.observed.to_numpy(), truth):
        raise ValueError("Changed moves-2 target")
    return f


def terms(f):
    direction = f.observed.to_numpy(dtype=int)
    y = np.eye(3)[direction]
    p, base = (f[k].to_numpy(dtype=float) for k in (CLASSES, BASE))
    a, b = (np.clip(z, 1e-12, 1) for z in (p, base))
    result = pd.DataFrame(
        dict(
            rows=1, model_brier=((p-y)**2).sum(axis=1), base_brier=((base-y)**2).sum(axis=1),
            brier_gain=((base-y)**2-(p-y)**2).sum(axis=1),
            log_gain=(y*(np.log(a)-np.log(b))).sum(axis=1),
            top_correct=p.argmax(axis=1)==direction, top_inside=p.argmax(axis=1)==1,
        ), index=f.index,
    )
    for i, side in enumerate(CLASSES):
        result[side+"_forecast"] = p[:, i]
        result[side+"_observed"] = y[:, i]
        result[side+"_bias"] = p[:, i]-y[:, i]
    return result


def _week(t):
    return t.normalize() - pd.to_timedelta(t.day_of_week, unit="D")


def shared_ci(term, a, b, cols):
    if term.empty:
        return None
    grid = pd.date_range(_week(a), _week(b-pd.Timedelta(nanoseconds=1)), freq="7D")
    w = term[["rows", *cols]].groupby(_week(term.index)).sum().reindex(grid, fill_value=0)
    usable = int((w.rows > 0).sum())
    if usable < MIN_WEEKS:
        return None
    n = len(w)
    weights = np.random.default_rng(463).multinomial(n, [1 / n]*n, size=DRAWS)
    totals = weights @ w.to_numpy()
    if (totals[:, 0] <= 0).any():
        return None
    q = np.quantile(totals[:, 1:] / totals[:, :1], [0.025, 0.975], axis=0)
    return dict(zip(cols, q.T.tolist(), strict=True))


def scheduled(a, b, cut, step):
    return max(0, min(
        math.ceil((b-a).total_seconds()/step),
        math.ceil((cut-a).total_seconds()/step)-1,
    ))


def period(term, a, b, cut, step):
    s = term[(term.index >= a) & (term.index < b)]
    total = scheduled(a, b, cut, step)
    if total <= 0 or len(s) > total:
        raise ValueError("Invalid scheduled opportunity count")
    out = dict(start=a.isoformat(), end=b.isoformat(), rows=len(s), scheduled=total,
               coverage=len(s)/total)
    if s.empty:
        return out
    out.update({k: float(s[k].mean()) for k in s if k != "rows"})
    cols = ["brier_gain", "log_gain", "down_bias", "up_bias"]
    out["week_ci95"] = shared_ci(s, a, b, cols)
    return out


def reliability(f, start, cut):
    table = {}
    for side, actual in (("down", 0), ("up", 2)):
        p = f[side].to_numpy()
        ix = np.searchsorted(TAIL_BINS[1:-1], p, side="right")
        y = f.observed.eq(actual).to_numpy()
        bins = []
        for j, (lo, hi) in enumerate(zip(TAIL_BINS[:-1], TAIL_BINS[1:], strict=True)):
            sel = ix == j
            if not sel.any():
                continue
            block = pd.DataFrame(dict(rows=1, bias=p[sel]-y[sel]), index=f.index[sel])
            ci = shared_ci(block, start, cut, ["bias"])
            bins.append(dict(
                low=lo, high=hi, n=int(sel.sum()), forecast=float(p[sel].mean()),
                realized=float(y[sel].mean()), events=int(y[sel].sum()),
                weeks=int(_week(f.index[sel]).nunique()), bias_ci95=ci["bias"] if ci else None,
            ))
        table[side] = dict(
            bins=bins, absolute_bin_bias=float(sum(
                r["n"] * abs(r["forecast"]-r["realized"]) for r in bins
            )/len(f)),
        )
    return table


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    cut = min(LOCK, holdout_start(cfg))
    if cut <= START:
        raise ValueError("No allowed diagnostic dates")
    rows = {}
    for h, step in HORIZONS.items():
        f = load(h, cut)
        term = terms(f)
        quarter = {}
        for a in pd.date_range(START, cut, inclusive="left", freq="QS"):
            end = a + pd.DateOffset(months=3)
            val = period(term, a, min(end, cut), cut, step)
            quarter[f"{a.year}Q{a.quarter}"] = dict(partial=end > cut) | val
        rows[h] = dict(
            full=period(term, START, cut, cut, step),
            quarter=quarter,
            reliability=reliability(f, START, cut),
        )
    print(json.dumps(dict(
        warning="Inspected development data. Coverage is archival, not live. Intervals descriptive.",
        units="Fraction; bias is forecast minus observed; positive score gain favors blend.",
        horizons=rows,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
