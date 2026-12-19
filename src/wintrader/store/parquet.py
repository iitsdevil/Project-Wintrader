"""Parquet backend: one file per dataset under ``root/<dataset id>.parquet``."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from wintrader.store.base import validate_frame


class ParquetStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, dataset: str) -> Path:
        return self.root / f"{dataset}.parquet"

    def upsert(self, dataset: str, frame: pd.DataFrame, overwrite: bool = False) -> int:
        new = validate_frame(frame)
        new = new[~new.index.duplicated(keep="last")]
        path = self._path(dataset)
        if path.exists():
            old = validate_frame(pd.read_parquet(path))
            added = int((~new.index.isin(old.index)).sum())
            # concat order + keep decides the winner for event times present in both
            pair, keep = ([old, new], "last") if overwrite else ([new, old], "last")
            merged = pd.concat(pair)
            merged = merged[~merged.index.duplicated(keep=keep)]
        else:
            added, merged = len(new), new
        if added == 0 and not overwrite:
            return 0
        merged = merged.sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written dataset
        return added

    def read(
        self, dataset: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
        *, available_before: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        path = self._path(dataset)
        if not path.exists():
            raise FileNotFoundError(f"dataset {dataset!r} not found - run `wintrader ingest` first")
        filters = [] if available_before is None else [("available_time", "<", available_before)]
        frame = validate_frame(pd.read_parquet(path, engine="pyarrow", filters=filters or None))
        if available_before is not None and not frame["available_time"].lt(available_before).all():
            raise ValueError(f"{dataset}: storage returned a row outside the availability bound")
        return frame.loc[start:end] if start is not None or end is not None else frame

    def last_event_time(self, dataset: str) -> pd.Timestamp | None:
        path = self._path(dataset)
        if not path.exists():
            return None
        index = pd.read_parquet(path, columns=[]).index
        return pd.Timestamp(index.max()).tz_convert("UTC") if len(index) else None

    def datasets(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(
            p.relative_to(self.root).with_suffix("").as_posix() for p in self.root.rglob("*.parquet")
        )
