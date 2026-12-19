"""Storage contract shared by every backend.

Every stored row carries three timestamps (all UTC) plus its origin:

- ``event_time``     (index) what the observation refers to: bar open, funding
                     settlement, calendar day of a daily statistic.
- ``available_time`` the earliest moment the value could have been known. ALL joins
                     onto decision times must use this column, never ``event_time``.
- ``ingested_at``    when our process actually wrote the row.
- ``source``         provider identifier.

History is immutable by default (first write wins). Providers revise past values;
silently overwriting them would plant knowledge from the future into old rows.
"""

from __future__ import annotations

import re
from typing import Protocol

import pandas as pd

META_COLUMNS = ["available_time", "source", "ingested_at"]
INDEX_NAME = "event_time"


def dataset_id(kind: str, source: str, name: str, entity: str = "GLOBAL") -> str:
    """Build a filesystem- and SQL-safe dataset id, e.g. ``ohlcv/binance/BTC-USDT/1h``."""
    parts = [re.sub(r"[^A-Za-z0-9_.-]+", "-", p).strip("-") for p in (kind, source, entity, name)]
    if not all(parts):
        raise ValueError(f"empty component in dataset id: {parts}")
    return "/".join(parts)


def _utc_ns(values: pd.DatetimeIndex | pd.Series, what: str):
    if getattr(values, "tz", None) is None and getattr(values.dtype, "tz", None) is None:
        raise ValueError(f"{what} must be timezone-aware (UTC)")
    converted = values.tz_convert("UTC") if isinstance(values, pd.DatetimeIndex) else (
        values.dt.tz_convert("UTC")
    )
    return converted.as_unit("ns") if isinstance(converted, pd.DatetimeIndex) else (
        converted.dt.as_unit("ns")
    )


def stamp(
    frame: pd.DataFrame,
    available_time: pd.DatetimeIndex | pd.Series,
    source: str,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Attach the metadata columns to a frame indexed by event time."""
    out = frame.copy()
    out.index = _utc_ns(pd.DatetimeIndex(out.index), "event_time").rename(INDEX_NAME)
    out["available_time"] = pd.DatetimeIndex(available_time)
    out["source"] = source
    out["ingested_at"] = now if now is not None else pd.Timestamp.now(tz="UTC")
    return validate_frame(out)


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes and enforce the storage contract. Raises ValueError if broken."""
    missing = [c for c in META_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing metadata columns: {missing}")
    out = frame.copy()
    out.index = _utc_ns(pd.DatetimeIndex(out.index), "event_time").rename(INDEX_NAME)
    for col in ("available_time", "ingested_at"):
        out[col] = _utc_ns(pd.Series(out[col]), col)
    if out.index.hasnans or out["available_time"].isna().any():
        raise ValueError("event_time / available_time contain NaT")
    if (out["available_time"].to_numpy() < out.index.to_numpy()).any():
        raise ValueError("available_time earlier than event_time: data cannot be known early")
    out["source"] = out["source"].astype(str)
    return out


class Store(Protocol):
    def upsert(self, dataset: str, frame: pd.DataFrame, overwrite: bool = False) -> int:
        """Insert rows; return how many NEW event times were added. Existing event times
        are left untouched unless ``overwrite`` is set (manual repair only)."""

    def read(
        self, dataset: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
        *, available_before: pd.Timestamp | None = None,
    ) -> pd.DataFrame: ...

    def last_event_time(self, dataset: str) -> pd.Timestamp | None: ...

    def datasets(self) -> list[str]: ...
