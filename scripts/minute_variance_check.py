"""Offline development-only test of minute information for hourly crypto risk.

Run from checkout root: python -B scripts/minute_variance_check.py

Frozen question: does the most recent hourly realized variance, built from
complete one-minute returns, improve next-hour variance forecasts beyond the
last 1, 24, and 168 hours of squared hourly close returns?

Fixed sample: BTC and SOL, own Binance monthly 1m ZIPs, 2021-25 only; four
annual out-of-sample folds (test 2022, 2023, 2024, 2025), expanding training and
only targets settled strictly before each training cutoff. Complete-input and
target masks are identical for baseline and candidate. Fits are separate by
coin. Both use OLS on logged variance proxies, a common 1e-12 variance floor,
and only training residuals for bias adjustment after exponentiating.
Next-hour target = sum of 60 squared minute log returns with no missing close.

Score matched QLIKE (lower is better). Require a lower mean for BOTH coins and
a negative upper 95% pooled paired week-cluster bootstrap bound (10,000 draws,
seed 249). Pool over common origins; average each origin's two coins equally.
Resampling uses UTC Monday weeks, preserving cross-coin dependence and some,
not all, serial dependence. Year slices are diagnostics, not selection rules.
This is one candidate compared on two coins, with zero trading trials. No
direction, live or trading changes. No writes or downloads when running.
The same history has been used in earlier research; a pass is not final or
forward validation and is not superiority to a production volatility model.

Development result: 34,720 paired hourly origins, 210 UTC Monday week groups.
Mean QLIKE 0.432968 -> 0.313631 (27.56% lower), BTC 25.79% lower and SOL
29.89% lower. Pooled paired difference -0.119337, 95% interval
[-0.139767, -0.103784]. The fixed exploratory criterion was MET.
"""

from pathlib import Path

import numpy as np
import pandas as pd

COINS = ("BTC", "SOL")
START = pd.Timestamp("2021-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
YEARS = tuple(range(2022, 2026))
MONTHS = tuple(f"{y}-{m:02d}" for y in range(2021, 2026) for m in range(1, 13))
MINUTE = pd.Timedelta(minutes=1)
HOUR = pd.Timedelta(hours=1)
FLOOR = 1e-12
BASE = ["r2_1", "r2_24", "r2_168"]
NEW = "min_var_1"


def monthly_close(symbol: str, month: str) -> pd.Series:
    """Read an explicitly allowed local month and verify timestamp bounds."""
    if symbol not in COINS or month not in MONTHS:
        raise ValueError("Not an approved development input")
    path = Path("data/minutes") / f"{symbol}USDT-1m-{month}.zip"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing local archive or unsupported symlink: {path}")
    raw = pd.read_csv(path, header=None, usecols=[0, 4])
    stamps = raw[0]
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
    values = raw[4].to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    return pd.Series(values, index=idx + MINUTE)


def frame(close: pd.Series) -> pd.DataFrame:
    """Hour-end index, complete minutes only, no cross-gap return."""
    if (
        len(close) == 0
        or close.index.tz is None
        or close.index.min() < START
        or close.index.max() >= STOP
        or not close.index.is_monotonic_increasing
        or not close.index.is_unique
    ):
        raise ValueError("Invalid or nondevelopment input grid")
    logclose = np.log(close.asfreq("min"))
    sqminute = logclose.diff().pow(2)
    hourly_min = sqminute.resample("h", label="right", closed="right").sum(min_count=60)
    hour_close = logclose.reindex(hourly_min.index)
    # Keep the hourly-close control on the same complete-hour support.
    sqhour = hour_close.diff().pow(2).where(hourly_min.notna())
    out = pd.DataFrame(
        {
            "r2_1": sqhour,
            "r2_24": sqhour.rolling(24).mean(),
            "r2_168": sqhour.rolling(168).mean(),
            NEW: hourly_min,
            "target": hourly_min.shift(-1),
        }
    )
    out["target_at"] = out.index + HOUR
    return out


def inputs(symbol: str) -> pd.DataFrame:
    closes = [monthly_close(symbol, month) for month in MONTHS]
    close = pd.concat(closes)
    return frame(close.loc[close.index < STOP])


def log_values(block: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.log(np.maximum(block[columns].to_numpy(), FLOOR))


def qlike(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ratio = np.maximum(y, FLOOR) / np.maximum(pred, FLOOR)
    return ratio - np.log(ratio) - 1.0


def fit_score(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    design = np.column_stack([np.ones(len(train)), log_values(train, columns)])
    target = log_values(train, ["target"]).ravel()
    coeff, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Training design is not full-rank")
    smear = np.exp(target - design @ coeff).mean()
    compare = np.column_stack([np.ones(len(test)), log_values(test, columns)])
    pred = np.exp(compare @ coeff) * smear
    if not np.isfinite(pred).all() or not (pred > 0).all():
        raise ValueError("Invalid variance prediction")
    return qlike(test["target"].to_numpy(), pred)


def replay(series: pd.DataFrame) -> pd.DataFrame:
    eligible = series.dropna()
    folds = []
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
        train = eligible.loc[eligible["target_at"] < start]
        test = eligible.loc[(eligible.index >= start) & (eligible["target_at"] < end)]
        if len(train) < 1000 or len(test) < 1000:
            raise ValueError(f"Insufficient complete-hour data for {year}")
        base = fit_score(train, test, BASE)
        new = fit_score(train, test, [*BASE, NEW])
        folds.append(pd.DataFrame({"base": base, "new": new}, index=test.index))
    return pd.concat(folds)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> None:
    a, b = a.align(b, join="inner", axis=0)
    if a.empty:
        raise ValueError("No common test origins")
    deltas = np.column_stack([x["new"].to_numpy() - x["base"].to_numpy() for x in (a, b)])
    pooled = pd.Series(deltas.mean(axis=1), index=a.index)
    # Resample complete week groups of paired loss changes; ratio weights hours.
    week = pooled.resample("W-MON", label="left", closed="left").agg(["sum", "count"])
    week = week[week["count"] > 0]
    rng = np.random.default_rng(249)
    replicate = rng.integers(len(week), size=(10000, len(week)))
    means = week["sum"].to_numpy()[replicate].sum(axis=1)
    means /= week["count"].to_numpy()[replicate].sum(axis=1)
    ci = np.quantile(means, [0.025, 0.975])
    print("Common origins:", len(pooled), "UTC week clusters:", len(week))
    for label, result in zip((*COINS, "Pooled"), (a, b, (a + b) / 2), strict=True):
        base, new = result.mean()
        print(
            f"{label} mean QLIKE: {base:.6f} -> {new:.6f} "
            f"({100 * (new / base - 1):+.2f}%)"
        )
    print(f"Pooled difference: {pooled.mean():.6f}; 95% week bootstrap: {ci}")
    for year in YEARS:
        mask = pooled.index.year == year
        print(f"{year}: {int(mask.sum())} origins; difference {pooled[mask].mean():.6f}")
    passed = bool((deltas.mean(axis=0) < 0).all() and ci[1] < 0)
    print("Exploratory criterion:", "MET" if passed else "NOT MET")
    print("Zero traded trials. Development only. No live promotion.")


def main() -> None:
    compare(*(replay(inputs(symbol)) for symbol in COINS))


if __name__ == "__main__":
    main()
