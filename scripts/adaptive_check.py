"""Compare one experimental range to the dashboard on fixed development data.

From the project root: python scripts/adaptive_check.py
Requires the existing minute archives and the archived projection-check CSV.
Only reads those inputs; does not launch the site, open its database, or write files.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wintrader import projection, pulse  # noqa: E402

CUT = pd.Timestamp("2026-02-14", tz="UTC")
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")


def raw_bars(pair):
    """Explicit archive allowlist, not a glob that can pick up held-out dates."""
    start = "2024-01" if pair == "JUPUSDT" else "2021-01"
    dates = list(pd.date_range(start, "2026-01", freq="MS").strftime("%Y-%m"))
    dates += [f"2026-02-{day:02d}" for day in range(1, 14)]
    parts = []
    for date in dates:
        path = ROOT / "data" / "minutes" / f"{pair}-1m-{date}.zip"
        bars = pd.read_csv(path, header=None, usecols=[0, 2, 3, 4, 5])
        opened = bars.pop(0)
        unit = "us" if opened.iloc[0] > 10**14 else "ms"
        bars.index = pd.to_datetime(opened, unit=unit, utc=True)
        bars.columns = ["high", "low", "close", "volume"]
        if bars.index.max() >= CUT:
            raise ValueError(f"{path.name} contains data outside the development period")
        parts.append(bars)
    return pd.concat(parts).sort_index().asfreq("min")


def aggregate(raw, step):
    """Match the original dashboard's spaced sample on complete UTC bars."""
    dt = pd.Timedelta(seconds=step)
    if step == 60:
        bars = raw.copy()
    else:
        groups = raw.resample(dt)
        bars = groups.agg(dict(high="max", low="min", close="last", volume="sum"))
        bars.loc[groups.close.count() != step // 60] = np.nan
    bars.index += dt
    return bars[bars.index < CUT]


def adaptive_range(close):
    """Estimate the next close using the empirical P10/P90 of scaled returns."""
    if len(close) != 722 or not np.isfinite(close).all() or close.min() <= 0:
        raise ValueError("Expected 722 valid closed prices")
    r = close.pct_change(fill_method=None)
    a = r.abs()
    scale = ((a.rolling(8).mean() + a.rolling(48).mean() + a.rolling(192).mean()) / 3).clip(
        lower=1e-8
    )
    # Each historical return was unpredictable at the timestamp of its own denominator.
    normalized = r / scale.shift()
    low, high = np.quantile(normalized.iloc[-529:], [0.1, 0.9]) * scale.iloc[-1]
    lo, hi = close.iloc[-1] * (1 + max(-0.999999, low)), close.iloc[-1] * (1 + high)
    if not (0 < lo <= hi < np.inf):
        raise ValueError("Invalid range")
    return lo, hi


def interval(lo, hi, price, actual):
    # Proper central 80% interval score, scaled by the price known at issue.
    loss = (hi - lo + 10 * (max(lo - actual, 0) + max(actual - hi, 0))) / price
    return np.array([1, loss, lo <= actual <= hi, (hi - lo) / price, actual < lo, actual > hi])


def score(bars):
    if bars.index.max() >= CUT:
        raise ValueError("Locked date")
    total = np.zeros((2, 6))
    point_inside = 0
    for t in range(721, len(bars) - 1, max(1, (len(bars) - 722) // 120)):
        window = bars.iloc[t - 721 : t + 2]
        if window.isna().any().any():
            continue
        origin = window.iloc[:-1]
        price = origin.close.iloc[-1]
        predicted = projection.predict(origin)
        lo, hi = adaptive_range(origin.close)
        actual = window.close.iloc[-1]
        point_inside += int(lo <= predicted["point"] <= hi)
        total[0] += interval(predicted["lower"], predicted["upper"], price, actual)
        total[1] += interval(lo, hi, price, actual)
    return total, point_inside


def main():
    archived = pd.read_csv(ROOT / "results" / "projection_check.csv").set_index(["pair", "h"])
    total = np.zeros((2, 6))
    wins = 0
    for pair in PAIRS:
        raw = raw_bars(pair)
        for h, step in pulse.STEPS.items():
            stats, point_inside = score(aggregate(raw, step))
            n, loss, cov = stats[:, :3].T
            row = archived.loc[pair, h]
            if row["n"] != n[0] or round(row["n"] * row["coverage"]) != cov[0]:
                raise ValueError(f"Projection baseline mismatch for {pair} {h}")
            wins += int(loss[1] < loss[0])
            total += stats
            delta = (loss[1] / loss[0] - 1) * 100
            print(
                f"{pair} {h}: {n[0]:.0f} rows, score {delta:+.2f}%, "
                f"hits {cov[0]:.0f} -> {cov[1]:.0f}, point inside {point_inside}",
                flush=True,
            )
        del raw
    n, loss, cov, width, low_misses, high_misses = total.T
    print(f"{wins}/{len(archived)} cells improved; {n[0]:.0f} paired closes")
    print(f"80% interval score: {loss[0] / n[0]:.8f} -> {loss[1] / n[1]:.8f}")
    print(f"Coverage: {100 * cov[0] / n[0]:.2f}% -> {100 * cov[1] / n[1]:.2f}%")
    print(f"Width (bp): {10000 * width[0] / n[0]:.2f} -> {10000 * width[1] / n[1]:.2f}")


if __name__ == "__main__":
    main()
