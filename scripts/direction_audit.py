"""Audit existing pooled direction scores; no trades, tuning or live changes.

From checkout after direction_replay.py: python scripts/direction_audit.py
Only annual development replays are read. 2022 supplies initial history.
The probability is conditional on a non-flat outcome AND a surge alert,
not the unconditional up probability displayed by Pulse. The surge side is
a different target (direction on large moves); agreement is a diagnostic.
All periods have been examined before. Descriptive results are not an edge.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from wintrader.config import load_config
from wintrader.holdout import guard_development, holdout_start

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
HORIZONS = ("1m", "5m", "15m", "1h", "4h")
GATE = 0.10  # Existing absolute score gate in direction_replay.py, NOT a probability.
FIRST_TEST = pd.Timestamp("2023-01-01", tz="UTC")
LOCK = pd.Timestamp("2026-02-14", tz="UTC")


def checked_rows(path, h, cfg):
    """Refuse missing time statistics or out-of-development rows before reading labels."""
    source = pq.ParquetFile(path)
    cut = min(LOCK, holdout_start(cfg))
    for group in range(source.num_row_groups):
        meta = source.metadata.row_group(group)
        for name in ("origin", "target"):
            col = meta.column(source.schema.names.index(name))
            stats = col.statistics
            if not stats or not stats.has_min_max or stats.null_count != 0 or stats.max >= cut:
                raise ValueError("Missing timestamps or locked replay")
    f = source.read(columns=["origin", "target", "score", "ret", "watch"]).to_pandas()
    if "origin" in f:
        f = f.set_index("origin")
    guard_development(f.index, cfg)
    guard_development(pd.DatetimeIndex(f.target), cfg)
    if (
        f.empty or f.index.tz is None or not f.index.is_unique
        or not f.index.is_monotonic_increasing or f.target.max() >= cut
        or not f.target.eq(f.index + pd.Timedelta(h.replace("m", "min"))).all()
        or not f.watch.isin([0, 1, 2]).all()
        or not np.isfinite(f[["score", "ret"]].to_numpy()).all()
    ):
        raise ValueError("Invalid replay")
    return f


def calibrate(alerts):
    """Expanding annual table across pairs within ONE horizon. No current-year labels."""
    f = alerts.copy()
    f["side"] = f.score > 0
    f["strong"] = f.score.abs() > GATE
    f["agree"] = f.side.eq(f.watch == 2)
    f["up"] = f.ret > 0
    f["bucket"] = np.char.add(
        np.where(f.side, "up", "down"), np.where(f.strong, "-high", "-low")
    )
    parts = []
    for year in sorted(set(f.index.year)):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        if start < FIRST_TEST:
            continue
        past = f[(f.target < start) & (f.ret != 0)]
        if past.empty:
            raise ValueError("No resolved non-flat history")
        test = f[f.index.year == year].copy()
        base = (past.up.sum() + 0.5) / (len(past) + 1)
        groups = past.groupby("bucket").up.agg(["sum", "size"])
        rates = (groups["sum"] + 0.5) / (groups["size"] + 1)
        test["base"] = base
        test["prob"] = test.bucket.map(rates).fillna(base)
        parts.append(test)
    if not parts:
        raise ValueError("No development evaluation rows")
    return pd.concat(parts)


def clustered(delta):
    """Approximate mean and 95% interval, clustered across assets/horizons by UTC week.

    Residual dependence across weeks and previously inspected data limit inference.
    No interval for fewer than 30 observed weeks.
    """
    if not len(delta):
        return np.nan, np.nan, np.nan
    by_week = delta.groupby(pd.Grouper(freq="W-SUN")).agg(["sum", "size"])
    by_week = by_week[by_week["size"] > 0]
    k, mean = len(by_week), delta.mean()
    if k < 30:
        return mean, np.nan, np.nan
    residual = by_week["sum"] - mean * by_week["size"]
    se = np.sqrt(k / (k - 1) * residual.pow(2).sum()) / len(delta)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def log_loss(y, p):
    return -np.where(y, np.log(p), np.log1p(-p))


def summary(f, bars):
    """Coverage counts ALL opportunities, even flat outcomes. Score only non-flats."""
    m = f.loc[f.ret != 0]
    y = m.up.astype(float)
    hit = m.side == m.up
    brier = (m.prob - y).pow(2)
    loss = pd.Series(log_loss(m.up, m.prob), index=m.index)
    delta, lower, upper = clustered(brier - (m.base - y).pow(2))
    big = m.ret.abs().round(12) >= 0.005
    per_cell = hit.groupby([m.pair, m.h]).agg(["mean", "size"])
    return dict(
        bars=bars, selected=len(f), coverage=len(f) / bars if bars else np.nan,
        nonflat=len(m), correct=int(hit.sum()), micro=hit.mean(), macro=per_cell["mean"].mean(),
        cells=len(per_cell), min_cell=per_cell["size"].min(),
        false_up=m.side[~m.up].mean(), missed_up=(~m.side[m.up]).mean(),
        big_n=int(big.sum()), big_hit=hit[big].mean(),
        brier=brier.mean(), delta_base=delta, lo95=lower, hi95=upper,
        delta_coinflip=brier.mean() - 0.25, logloss=loss.mean(),
        delta_log_base=(loss - log_loss(m.up, m.base)).mean(),
        delta_log_coinflip=loss.mean() - np.log(2),
    )


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    frames, counts = [], {}
    for h in HORIZONS:
        alerts = []
        for pair in PAIRS:
            f = checked_rows(ROOT / "reports/direction" / f"scored-{pair}-{h}.parquet", h, cfg)
            counts[pair, h] = int((f.index >= FIRST_TEST).sum())
            alerts.append(f[f.watch != 1].assign(pair=pair, h=h))
        frames.append(calibrate(pd.concat(alerts)))
    all_alerts = pd.concat(frames).sort_index()
    groups = {
        "all alerts": all_alerts,
        "agree": all_alerts[all_alerts.agree],
        "disagree": all_alerts[~all_alerts.agree],
        "existing selective": all_alerts[all_alerts.strong],
    }
    total = sum(counts.values())
    print("Development diagnostic only. No trading rule or calibrated live probabilities.")
    print("Conditional on non-flat alerts. Coverage counts selected rows / all test bars.")
    print("Negative score deltas favor historical score bins. Approximate UTC-week intervals.")
    print("Hits refer to the original direction score signs; proper scores to prior bin rates.")
    rows = {key: summary(f, total) for key, f in groups.items()}
    for key, f in all_alerts.groupby(["pair", "h"]):
        rows[" ".join(key)] = summary(f, counts[key])
    print(pd.DataFrame(rows).T.to_string(float_format="{:.6f}".format))
    nonflat = all_alerts[all_alerts.ret != 0]
    reliability = nonflat.groupby(["h", "bucket"]).agg(
        n=("up", "size"), expected=("prob", "mean"), observed=("up", "mean")
    )
    print("Reliability per horizon and historical score bucket (high = |score| > 0.10):")
    print(reliability.to_string(float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
