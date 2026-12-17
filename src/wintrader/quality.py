"""Data quality checks: missing bars, duplicates, outliers, broken bars, stale feeds.

Checks only REPORT. Raw data is never altered here; gap filling for modelling happens
causally at load time (``wintrader.data.ohlcv.clean_ohlcv``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader.config import QualityConfig
from wintrader.data.ohlcv import OHLCV_COLUMNS
from wintrader.ingest.base import Job
from wintrader.ingest.runner import JobResult
from wintrader.store.base import META_COLUMNS, Store

log = logging.getLogger(__name__)


def find_gaps(index: pd.DatetimeIndex, frequency: pd.Timedelta) -> pd.DataFrame:
    """Intervals where consecutive events are further apart than expected.

    A spacing counts as a gap when it exceeds 1.5x ``frequency``; this tolerates
    timestamp jitter and feeds that occasionally publish MORE often than nominal.
    Returns one row per gap: last event before, first event after, missing count.
    """
    index = index.sort_values()
    spacing = index[1:] - index[:-1]
    is_gap = spacing > frequency * 1.5
    return pd.DataFrame({
        "after": index[:-1][is_gap],
        "before": index[1:][is_gap],
        "missing": (np.round(spacing[is_gap] / frequency) - 1).astype(int),
    })


def find_outliers(values: pd.Series, mad_threshold: float) -> pd.Series:
    """Rows whose log change is more than ``mad_threshold`` robust standard deviations
    (median absolute deviation) from the median change. Returns the offending values."""
    positive = values[values > 0]
    change = np.log(positive).diff().dropna()
    mad = (change - change.median()).abs().median()
    if not mad > 0:
        return values.iloc[:0]
    score = (change - change.median()).abs() / (1.4826 * mad)
    return values.loc[score[score > mad_threshold].index]


def find_bad_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Bars that are internally inconsistent: non-positive prices, negative volume,
    high below open/close/low, or low above open/close."""
    o, h, l, c, v = (frame[k] for k in OHLCV_COLUMNS)  # noqa: E741
    bad = (
        (frame[["open", "high", "low", "close"]] <= 0).any(axis=1) | (v < 0)
        | (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)
        | frame[OHLCV_COLUMNS].isna().any(axis=1)
    )
    return frame[bad]


def check_dataset(
    frame: pd.DataFrame,
    frequency: pd.Timedelta | None,
    stale_after: pd.Timedelta,
    cfg: QualityConfig,
    now: pd.Timestamp,
) -> dict[str, Any]:
    values = frame.drop(columns=META_COLUMNS)
    is_ohlcv = set(OHLCV_COLUMNS) <= set(values.columns)
    last_available = frame["available_time"].max()
    age = now - last_available
    report: dict[str, Any] = {
        "rows": len(frame),
        "first_event": frame.index.min().isoformat(),
        "last_event": frame.index.max().isoformat(),
        "last_available": last_available.isoformat(),
        "age_hours": round(age.total_seconds() / 3600, 1),
        "stale": bool(age > stale_after),
        "duplicate_events": int(frame.index.duplicated().sum()),
        "unsorted": not frame.index.is_monotonic_increasing,
        "nan_values": int(values.isna().sum().sum()),
    }
    if frequency is not None:
        gaps = find_gaps(frame.index, frequency)
        report["gaps"] = len(gaps)
        report["missing_points"] = int(gaps["missing"].sum())
        report["largest_gaps"] = [
            {"after": g.after.isoformat(), "before": g.before.isoformat(), "missing": int(g.missing)}
            for g in gaps.nlargest(cfg.max_listed, "missing").itertuples()
        ]
    outlier_column = "close" if is_ohlcv else values.columns[0]
    outliers = find_outliers(values[outlier_column], cfg.outlier_mad_threshold)
    report["outliers"] = len(outliers)
    report["outlier_examples"] = [t.isoformat() for t in outliers.index[: cfg.max_listed]]
    if is_ohlcv:
        report["bad_bars"] = len(find_bad_bars(values))
        flat = (values["volume"] == 0) & (values["high"] == values["low"])
        report["zero_volume_flat_bars"] = int(flat.sum())
    return report


def _status(r: dict[str, Any]) -> str:
    if r.get("error") or r.get("stale") or r.get("bad_bars") or r.get("duplicate_events"):
        return "FAIL"
    return "WARN" if r.get("gaps") or r.get("outliers") or r.get("nan_values") else "OK"


def quality_report(
    jobs: Iterable[Job],
    store: Store,
    cfg: QualityConfig,
    now: pd.Timestamp | None = None,
    ingest_results: Iterable[JobResult] = (),
) -> dict[str, dict[str, Any]]:
    """Check every configured dataset; a configured dataset that is absent is a failure."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    by_dataset = {r.dataset: r for r in ingest_results}
    report: dict[str, dict[str, Any]] = {}
    for job in jobs:
        try:
            entry = check_dataset(store.read(job.dataset), job.frequency, job.stale_after, cfg, now)
        except FileNotFoundError:
            entry = {"error": "dataset missing from store"}
        res = by_dataset.get(job.dataset)
        if res is not None:
            entry["last_ingest"] = {
                "added": res.added, "duplicates_in_batch": res.duplicates, "error": res.error,
            }
            if res.error:
                entry["error"] = res.error
        entry["status"] = _status(entry)
        report[job.dataset] = entry
    return report


def log_report(report: dict[str, dict[str, Any]], path: Path, now: pd.Timestamp) -> pd.DataFrame:
    """Write the full report as JSON and return/log a one-line-per-dataset summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"generated_at": now.isoformat(), "datasets": report}, indent=2),
        encoding="utf-8",
    )
    keys = ["status", "rows", "last_event", "age_hours", "gaps", "missing_points", "outliers",
            "bad_bars", "duplicate_events", "error"]
    table = pd.DataFrame({name: {k: r.get(k) for k in keys} for name, r in report.items()}).T
    for name, r in report.items():
        level = {"OK": logging.INFO, "WARN": logging.WARNING, "FAIL": logging.ERROR}[r["status"]]
        log.log(level, "%s %s gaps=%s outliers=%s stale=%s %s", r["status"], name,
                r.get("gaps"), r.get("outliers"), r.get("stale"), r.get("error") or "")
    return table
