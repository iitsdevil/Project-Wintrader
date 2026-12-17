"""Runs ingestion jobs incrementally and isolates their failures from each other."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from wintrader.ingest.base import Job
from wintrader.store.base import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobResult:
    dataset: str
    fetched: int = 0
    added: int = 0
    duplicates: int = 0
    not_yet_available: int = 0
    error: str | None = None


def run_job(job: Job, store: Store, now: pd.Timestamp | None = None) -> JobResult:
    """Fetch everything after the last stored event and append it.

    Rows whose ``available_time`` lies in the future (a bar still forming, a daily
    statistic for an unfinished day) are dropped: they are provisional and would be
    frozen into immutable history with a value that can still change.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    since = store.last_event_time(job.dataset)
    frame = job.fetch(since)
    fetched = len(frame)
    duplicates = int(frame.index.duplicated().sum())
    frame = frame[~frame.index.duplicated(keep="last")]
    pending = frame["available_time"] > now
    frame = frame[~pending]
    if since is not None:
        frame = frame[frame.index > since]
    added = store.upsert(job.dataset, frame) if len(frame) else 0
    return JobResult(job.dataset, fetched, added, duplicates, int(pending.sum()))


def run_jobs(jobs: Iterable[Job], store: Store, now: pd.Timestamp | None = None) -> list[JobResult]:
    results = []
    for job in jobs:
        try:
            res = run_job(job, store, now)
            log.info("%-55s +%d rows (fetched %d)", res.dataset, res.added, res.fetched)
        except Exception as exc:  # noqa: BLE001 - one broken feed must not stop the rest
            log.error("%s FAILED: %s: %s", job.dataset, type(exc).__name__, exc)
            res = JobResult(job.dataset, error=f"{type(exc).__name__}: {exc}")
        results.append(res)
    return results
