"""Offline research: scheduled FOMC risk, not direction or a live signal.

Run from the checkout root: python -B scripts/fomc_volatility_check.py
Uses the project's original Binance 1m ZIPs only (BTC and SOL, 2021-25).
No network calls, model writes, ledger writes or changes to configuration.

Pre-specified exploratory check after inspecting a related descriptive event
study. At 13:55 New York time on each originally scheduled statement day,
estimate the magnitude of the next hour's close-to-close percentage return.
The comparator is the median absolute return on the preceding 168 disjoint
hourly windows ending at 13:55 (at least 144 must be complete). The candidate
multiplies that comparator by the median of all earlier realized-to-baseline
ratios across both assets, after eight complete paired dates. Score on the
same dates by absolute error, equal weight per coin and date. Require lower
mean error on each asset AND a negative upper 95% paired date-bootstrap bound
(10,000 draws, seed 249) before considering further validation.

2022-25 replay: 32 test dates following 8 warm-up dates. Paired mean absolute
error 124.81 -> 102.36 basis points; difference -22.45 bp, 95% interval
[-47.18, +3.10] bp. The gate FAILED. Prior inspection, small sample, serial
dependence between meetings, backfilled bars and unknown historical arrival
delays all limit inference. Resampling clusters preserves contemporaneous
BTC/SOL dependence but does not remove dependence across dates. The event
times are not the dashboard's native hourly bar boundaries. Do not deploy.
Zero traded trials; no trading simulation, directional tuning or holdout.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# Day two of each regular meeting as published in the PREVIOUS year, not
# retrospectively conditioned on the statement's actual release or contents.
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20200702a.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20210604a.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20220624a.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20230623a.htm
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20240809a.htm
# 14:00 ET convention also predates the sample:
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20201216a.htm
DATES = {
    2021: "0127 0317 0428 0616 0728 0922 1103 1215",
    2022: "0126 0316 0504 0615 0727 0921 1102 1214",
    2023: "0201 0322 0503 0614 0726 0920 1101 1213",
    2024: "0131 0320 0501 0612 0731 0918 1107 1218",
    2025: "0129 0319 0507 0618 0730 0917 1029 1210",
}
PAIRS = ("BTC", "SOL")
MONTHS = frozenset(f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13))
START = pd.Timestamp("2021-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")  # Strictly earlier than the locked period.
MINUTE = pd.Timedelta(minutes=1)


@lru_cache(maxsize=6)
def prices(symbol: str, month: str) -> pd.Series:
    """Load only whitelisted monthly files; index by completed minute."""
    if symbol not in PAIRS or month not in MONTHS:
        raise ValueError("Outside the pre-specified development files")
    path = Path("data/minutes") / f"{symbol}USDT-1m-{month}.zip"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing local archive or unsupported symlink: {path}")
    hist = pd.read_csv(path, header=None, usecols=[0, 4])
    stamps = hist[0]
    unit = "us" if stamps.iloc[0] > 10**14 else "ms"
    idx = pd.DatetimeIndex(pd.to_datetime(stamps, unit=unit, utc=True))
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    if (
        idx.hasnans
        or not idx.is_monotonic_increasing
        or not idx.is_unique
        or idx.min() < first
        or idx.max() >= first + pd.offsets.MonthBegin(1)
        or not idx.floor("min").equals(idx)
    ):
        raise ValueError(f"Invalid archive timestamps: {path}")
    close = pd.Series(hist[4].to_numpy(dtype=float), index=idx + MINUTE)
    return close.where(close.gt(0) & np.isfinite(close))


def event(symbol: str, origin: pd.Timestamp) -> np.ndarray | None:
    """Compute candidate inputs from prior completed hours; keep target separate."""
    start = origin - pd.Timedelta(hours=168)
    end = origin + pd.Timedelta(hours=1)
    if start < START or end >= STOP:
        raise ValueError("Window outside the pre-specified development sample")
    idx = pd.date_range(start, end, freq="min", tz="UTC")
    months = sorted(set((idx - MINUTE).strftime("%Y-%m")))
    close = pd.concat([prices(symbol, m) for m in months]).reindex(idx).to_numpy()
    hourly = np.lib.stride_tricks.sliding_window_view(close, 61)[::60]
    moves = np.where(
        np.isfinite(hourly).all(axis=1),
        np.abs(hourly[:, -1] / hourly[:, 0] - 1),
        np.nan,
    )
    previous, outcome = moves[:-1], moves[-1]
    count = int(np.isfinite(previous).sum())
    if count < 144 or not np.isfinite(outcome):
        return None
    baseline = np.nanmedian(previous)
    if baseline <= 0 or not np.isfinite(baseline):
        return None
    return np.array([baseline, outcome, count])


def main() -> None:
    history: list[np.ndarray] = []
    rows = []
    for year, days in DATES.items():
        for day in days.split():
            date = f"{year}-{day[:2]}-{day[2:]}"
            origin = pd.Timestamp(f"{date} 13:55", tz="America/New_York").tz_convert("UTC")
            btc, sol = (event(sym, origin) for sym in PAIRS)
            if btc is None or sol is None:
                print("Incomplete paired date:", date)
                continue
            baseline, outcome, count = np.stack([btc, sol]).T
            if len(history) >= 8:
                multiplier = np.median(np.stack(history))
                rows.append((date, baseline, outcome, baseline * multiplier, count))
            # Add both coins only AFTER predicting the current event.
            history.append(outcome / baseline)

    if not rows:
        raise ValueError("No eligible paired dates after warm-up")
    b, y, c, counts = np.stack([np.stack(row[1:]) for row in rows]).transpose(1, 0, 2)
    base_loss = np.abs(y - b)
    test_loss = np.abs(y - c)
    diff = test_loss - base_loss
    by_date = diff.mean(axis=1)
    draws = np.random.default_rng(249).choice(by_date, size=(10000, len(rows)), replace=True)
    ci = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    print("Complete dates:", len(history), "scored:", len(rows), "min hours:", int(counts.min()))
    print("Test period:", rows[0][0], "through", rows[-1][0])
    for i, name in enumerate((*PAIRS, "Pooled")):
        a = base_loss[:, i] if i < 2 else base_loss.mean(axis=1)
        z = test_loss[:, i] if i < 2 else test_loss.mean(axis=1)
        print(
            f"{name} MAE bp: {a.mean() * 10000:.4f} -> {z.mean() * 10000:.4f}; "
            f"date wins: {int((z < a).sum())}/{len(rows)}"
        )
    print("Difference bp:", by_date.mean() * 10000, "95% date bootstrap bp:", ci * 10000)
    passed = bool((diff.mean(axis=0) < 0).all() and ci[1] < 0)
    print("Exploratory criterion:", "MET" if passed else "NOT MET")
    print("Zero traded trials. Development only. No live promotion.")


if __name__ == "__main__":
    main()
