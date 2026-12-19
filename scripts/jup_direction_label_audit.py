"""Read-only JUP directional sensitivity of existing annual development alerts.

Run from the checkout with the project Python: python -B scripts/jup_direction_label_audit.py
Bands describe realized outcomes on one frozen alert universe; they do not filter live calls.
This is a previously inspected sample, not a fresh performance test or a trading strategy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LOCK = pd.Timestamp("2026-02-14", tz="UTC")
STEPS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}


def read_prelock(path: Path, columns: list[str]) -> pd.DataFrame:
    """Do not read outcome columns until every row group proves it ends prelock."""
    source = pq.ParquetFile(path)
    for i in range(source.num_row_groups):
        for name in ("origin", "target"):
            column = source.metadata.row_group(i).column(source.schema.names.index(name))
            stats = column.statistics
            if not stats or not stats.has_min_max or stats.null_count != 0 or stats.max >= LOCK:
                raise ValueError(f"Missing timing evidence or outside development: {path.name}")
    rows = source.read(columns=["origin", "target", *columns]).to_pandas()
    if "origin" in rows:
        rows = rows.set_index("origin")
    if (
        rows.empty
        or rows.index.tz is None
        or rows.target.dt.tz is None
        or not rows.index.is_monotonic_increasing
        or not rows.index.is_unique
        or rows.index.max() >= LOCK
        or rows.target.max() >= LOCK
    ):
        raise ValueError(f"Invalid time index: {path.name}")
    return rows


def load(h: str) -> pd.DataFrame:
    filename = f"scored-JUPUSDT-{h}.parquet"  # Never substitute a moving or live file.
    f = read_prelock(
        ROOT / "reports/direction" / filename, ["score", "ret", "watch", "up", "down"],
    )
    s = read_prelock(ROOT / "reports/surge" / filename, ["price", "outcome", "last", "watch"])
    if (
        not f.index.equals(s.index)
        or not f.target.equals(s.target)
        or not f.watch.equals(s.watch)
        or not f.watch.isin([0, 1, 2]).all()
        or not f.target.eq(f.index + pd.Timedelta(seconds=STEPS[h])).all()
    ):
        raise ValueError(f"Different forecast universe: {filename}")
    f = f.join(s[["price", "outcome", "last"]])
    amounts = f.drop(columns=["target", "watch"])
    if (
        not np.isfinite(amounts.to_numpy()).all()
        or (f[["price", "outcome"]] <= 0).any().any()
        or not np.allclose(f.ret, f.outcome / f.price - 1, atol=1e-14, rtol=0)
    ):
        raise ValueError(f"Invalid realized returns: {filename}")
    return f.loc[f.watch != 1]


def classes(f: pd.DataFrame) -> dict[str, pd.Series]:
    """Fixed economic scale checks; 50 bp matches the actual large-move label."""
    flat = f.outcome == f.price
    magnitude = (f.outcome / f.price - 1).round(12).abs()
    return {
        "all (flat=non-up)": pd.Series(True, index=f.index),
        "all nonflat": ~flat,
        "exact flat": flat,
        "0..5 bp": ~flat & (magnitude < 0.0005),
        "5..20 bp": (magnitude >= 0.0005) & (magnitude < 0.002),
        "20..50 bp": (magnitude >= 0.002) & (magnitude < 0.005),
        "50+ bp": magnitude >= 0.005,
    }


def evaluate(f: pd.DataFrame, h: str) -> list[dict]:
    up = f.outcome > f.price
    predictions = {"ridge": f.score > 0, "original": f.up > f.down,
                   "reversal": f["last"] <= 0, "nonup": pd.Series(False, index=f.index)}
    results = []
    for name, mask in classes(f).items():
        n = int(mask.sum())
        # A flat is not a direction; report its frequency, rather than ranking all-down.
        hits = {key: (call[mask] == up[mask]).mean() if n and name != "exact flat" else np.nan
                for key, call in predictions.items()}
        results.append(
            dict(h=h, bucket=name, n=n, share=n / len(f), **hits)
        )
    return results


def self_test() -> None:
    # Exactly at 5/20/50 bp, immediately below 5 bp, a negative 50 bp, and exact flats.
    f = pd.DataFrame({
        "price": 10_000, "outcome": [10_000, 10_004, 10_005, 10_020, 10_050, 9_950],
        "score": [0, -1, 1, 0, 1, -1], "up": [.4, .7, .8, .3, .5, .4],
        "down": [.4, .3, .2, .7, .3, .6], "last": [0, 0, -1, 0, 0, 1],
    })
    groups = classes(f)
    assert [list(groups[k][groups[k]].index) for k in list(groups)[2:]] == [
        [0], [1], [2], [3], [4, 5],
    ]
    rows = {r["bucket"]: r for r in evaluate(f, "1m")}
    assert rows["all nonflat"]["n"] == 5
    assert rows["50+ bp"]["ridge"] == 1 and rows["50+ bp"]["original"] == 1
    assert rows["20..50 bp"]["reversal"] == 1 and rows["20..50 bp"]["ridge"] == 0
    assert np.isnan(rows["exact flat"]["ridge"])
    print("JUP label sensitivity self-test passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit("Use no arguments or --self-test")
    else:
        table = pd.DataFrame([row for h in STEPS for row in evaluate(load(h), h)])
        print("Previously inspected annual JUP surge-alert universe; retrospective outcome bands.")
        print("Do not choose live calls by realized movement. Ties in model scores call non-up.")
        print(table.to_string(index=False, float_format=lambda x: f"{100*x:.2f}%"))

