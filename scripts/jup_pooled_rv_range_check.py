"""One JUP-first pooled 80% hourly interval experiment; development only.

Uses verified local minute archives from December 2024 through December 2025.
No live, locked or network data. No return point, direction, trade or deployment.

Freeze: one pooled BTC/SOL/JUP candidate using latest completed hour's
realized volatility (square root of summed squared minute log returns) and
529 complete signed hourly returns each, normalized by the scale that
preceded each return. Apply the pooled empirical P10/P90 to the current local
scale. Compare to existing unpooled adaptive range and the identical pooled
design with the old mean-absolute 8/48/192 scale. JUP-first fixed gate: 95%
sample support for every coin, JUP coverage 75-85%, JUP proper interval score
improves >=2% with paired week-bootstrap upper difference <0 vs both
controls, and neither BTC nor SOL worsens >5% vs existing adaptive.
Pool retrospectively on all observed past labels at each origin, never on
that origin's next result. This is not an untouched or live sample.

Result: 8,759/8,759 paired hours each. JUP proper interval scores were
0.04091238 unpooled slow, 0.04090482 pooled slow and 0.04056247 pooled-RV.
Coverage 79.6552% -> 80.3060% vs unpooled and average width 258.00 -> 272.41 bp.
JUP interval-score gains were 0.855% and 0.837%, respectively. Paired 95%
week-bootstrap bounds crossed zero (unpooled [-0.00078384, 0.00017172],
pooled [-0.00076662, 0.00017041]). BTC and SOL interval scores fell 3.605%
and 2.097% vs unpooled, but the pre-registered JUP gate FAILED. No subgroup
selection, tuning, trade simulation, or live deployment. Zero traded trials.
Run from exact checkout: python -B scripts/jup_pooled_rv_range_check.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("scripts").resolve()))
from adaptive_check import adaptive_range  # noqa: E402
from jup_variance_transfer import PAIRS, read_month  # noqa: E402

FIT = pd.Timestamp("2024-12-01", tz="UTC")
START = pd.Timestamp("2025-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
DATES = pd.date_range(FIT, pd.Timestamp("2025-12-01", tz="UTC"), freq="MS")
HOUR = pd.Timedelta(hours=1)
N = 529
FLOOR = 1e-8


def load(pair):
    minute = pd.concat([read_month(pair, date) for date in DATES])
    if not minute.index.is_unique or minute.index.max() > STOP:
        raise ValueError("Unexpected minute input")
    minute = minute[minute.index < STOP].asfreq("min")
    rv = (
        np.log(minute).diff().pow(2)
        .resample("h", label="right", closed="right").sum(min_count=60)
    )
    close = minute.reindex(rv.index).where(rv.notna())
    return pd.DataFrame({"price": close, "realized": np.sqrt(rv).clip(lower=FLOOR)})


def scale_slow(ret):
    a = ret.abs()
    return ((a.rolling(8).mean() + a.rolling(48).mean() + a.rolling(192).mean()) / 3).clip(
        lower=FLOOR
    )


def pooled_quantiles(z):
    z = z.select_dtypes(include=["number"])
    if list(z.columns) != list(PAIRS):
        raise ValueError("All three sources must be present in a fixed order")
    windows = np.lib.stride_tricks.sliding_window_view(z.to_numpy(), N, axis=0)
    out = np.full((len(z), 2), np.nan)
    for i in range(0, len(windows), 128):
        batch = windows[i:i + 128].reshape(-1, len(PAIRS) * N)
        good = np.isfinite(batch).all(axis=1)
        if good.any():
            out[i + N - 1 + np.flatnonzero(good)] = np.quantile(batch[good], [0.1, 0.9], axis=1).T
    return pd.DataFrame(out, index=z.index, columns=["lo", "hi"])


def bounds(px, a, b, s):
    lo = px * (1 + (a * s).clip(lower=-0.999999))
    hi = px * (1 + b * s)
    if ((lo > hi) | (hi <= 0)).any():
        raise ValueError("Invalid ordered interval")
    return lo, hi


def score(lo, hi, px, actual):
    under = (lo - actual).clip(lower=0)
    over = (actual - hi).clip(lower=0)
    return pd.DataFrame({
        "loss": (hi - lo + 10 * (under + over)) / px,
        "inside": (lo <= actual) & (actual <= hi),
        "width_bp": (hi - lo) / px * 1e4,
    })


def paired_outputs(bars):
    px = pd.DataFrame({p: bars[p].price for p in PAIRS})
    rv = pd.DataFrame({p: bars[p].realized for p in PAIRS})
    r = px.pct_change(fill_method=None)
    old_scale = scale_slow(r)
    # A historical normalized return can use only the scale known before it happened.
    zslow = r / old_scale.shift()
    qslow = pooled_quantiles(zslow)
    qfast = pooled_quantiles(r / rv.shift())
    final = {}
    for p in PAIRS:
        same = px[p].shift(-1)
        # Single local baseline is identical to existing adaptive_range with 722 samples.
        a = zslow[p].rolling(N).quantile(0.1)
        b = zslow[p].rolling(N).quantile(0.9)
        l0, h0 = bounds(px[p], a, b, old_scale[p])
        l1, h1 = bounds(px[p], qslow.lo, qslow.hi, old_scale[p])
        l2, h2 = bounds(px[p], qfast.lo, qfast.hi, rv[p])
        valid = px[p].rolling(722).count().eq(722)
        mask = (px.index >= START) & (px.index + HOUR < STOP) & valid & same.notna()
        # A direct endpoint check guards against accidental divergence from the old band.
        ready = np.flatnonzero(mask & l0.notna() & h0.notna())
        t = int(ready[len(ready)//2])
        orig = adaptive_range(px[p].iloc[t-721:t+1])
        np.testing.assert_allclose(orig, (l0.iloc[t], h0.iloc[t]), rtol=1e-12)
        report = pd.concat(
            {
                "local_slow": score(l0, h0, px[p], same),
                "pooled_slow": score(l1, h1, px[p], same),
                "pooled_rv": score(l2, h2, px[p], same),
            },
            axis=1,
        )
        final[p] = report.loc[mask].dropna()
    return final


def block_difference(loss):
    diffs = pd.DataFrame({
        "local_slow": loss.pooled_rv - loss.local_slow,
        "pooled_slow": loss.pooled_rv - loss.pooled_slow,
    })
    w = diffs.resample("W-MON", label="left", closed="left")
    sums, counts = w.sum().to_numpy(), w.size().to_numpy()
    rng = np.random.default_rng(606)
    selected = rng.integers(len(counts), size=(10_000, len(counts)))
    average = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)[:, None]
    return np.quantile(average, [0.025, 0.975], axis=0)


def report(outputs):
    n_total = int((STOP - START) / HOUR) - 1
    gate_other = True
    gate_jup = False
    for p in PAIRS:
        frame = outputs[p]
        mat = frame.xs("loss", level=1, axis=1)
        band = frame.xs("inside", level=1, axis=1).mean()
        width = frame.xs("width_bp", level=1, axis=1).mean()
        a, b, c = scores = mat.mean()
        print(f"{p}: {len(frame)}/{n_total}, local-slow / pooled-slow / pooled-RV", flush=True)
        print(f"  score: {scores.to_numpy().round(8)}; coverage: {band.to_numpy().round(6)};"
              f" width bp: {width.to_numpy().round(4)}")
        print(f"  new relative improvement vs local-slow {1-c/a:.3%}, vs pooled-slow {1-c/b:.3%}")
        enough = len(frame) >= n_total * .95
        if p == "JUPUSDT":
            limits = block_difference(mat)
            print("  95% paired week-bootstrap diffs; local/pooled:", limits)
            gate_jup = (enough and .75 <= band.pooled_rv <= .85
                        and c <= .98 * min(a, b) and (limits[1] < 0).all())
        else:
            gate_other &= enough and c <= 1.05 * a
    print("JUP range gate:", "MET (development only)" if gate_jup and gate_other else "NOT MET")
    print("Zero traded trials. No changes to point estimates, direction, or live forecasts.")


if __name__ == "__main__":
    report(paired_outputs({p: load(p) for p in PAIRS}))
