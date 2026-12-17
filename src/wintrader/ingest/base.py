"""Shared ingestion plumbing: retry with backoff, rate limiting, HTTP, the Job contract."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import pandas as pd
import requests

from wintrader.config import HttpConfig

log = logging.getLogger(__name__)
T = TypeVar("T")


class RetryableError(Exception):
    """Transient failure (timeout, 429, 5xx). ``retry_after`` is the server's hint."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def retry(
    fn: Callable[[], T],
    *,
    max_retries: int,
    backoff_base_s: float,
    backoff_max_s: float,
    retry_on: tuple[type[BaseException], ...],
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
) -> T:
    """Call ``fn``; on a retryable error wait base * 2^attempt (capped, with up to 25%
    jitter, or the server's Retry-After if longer) and try again."""
    attempt = 0
    while True:
        try:
            return fn()
        except retry_on as exc:
            if attempt >= max_retries:
                raise
            delay = min(backoff_max_s, backoff_base_s * 2**attempt) * (1 + 0.25 * jitter())
            delay = max(delay, getattr(exc, "retry_after", None) or 0.0)
            log.warning("retry %d/%d in %.1fs: %s", attempt + 1, max_retries, delay, exc)
            sleep(delay)
            attempt += 1


@dataclass
class RateLimiter:
    """Guarantees at least ``min_interval_s`` between consecutive calls."""

    min_interval_s: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _last: float | None = field(default=None, init=False)

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None:
            remaining = self.min_interval_s - (now - self._last)
            if remaining > 0:
                self.sleep(remaining)
                now = self.clock()
        self._last = now


class HttpClient:
    """Rate-limited JSON GET with retries. One limiter per host."""

    def __init__(self, cfg: HttpConfig, session: requests.Session | None = None) -> None:
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "market-data-client")
        self._limiters: dict[str, RateLimiter] = {}

    def _once(self, url: str, params: dict[str, Any] | None) -> Any:
        host = url.split("/")[2]
        self._limiters.setdefault(host, RateLimiter(self.cfg.min_interval_s)).wait()
        try:
            resp = self.session.get(url, params=params, timeout=self.cfg.timeout_s)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise RetryableError(f"{host}: {exc}") from exc
        if resp.status_code == 429 or resp.status_code >= 500:
            hint = resp.headers.get("Retry-After", "")
            raise RetryableError(
                f"{host}: HTTP {resp.status_code}", float(hint) if hint.isdigit() else None
            )
        resp.raise_for_status()
        return resp.json()

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return with_retry(lambda: self._once(url, params), self.cfg, (RetryableError,))


def with_retry(
    fn: Callable[[], T], cfg: HttpConfig, retry_on: tuple[type[BaseException], ...]
) -> T:
    return retry(
        fn, max_retries=cfg.max_retries, backoff_base_s=cfg.backoff_base_s,
        backoff_max_s=cfg.backoff_max_s, retry_on=retry_on,
    )


class Job(Protocol):
    """One dataset from one source. Implement this to plug in a new feed.

    ``fetch(since)`` returns a frame that satisfies the storage contract (see
    ``wintrader.store.base``) with event times strictly after ``since`` when given.
    """

    dataset: str
    group: str  # ohlcv | derivatives | onchain | sentiment | macro
    frequency: pd.Timedelta | None  # expected spacing; None = irregular (no gap check)
    stale_after: pd.Timedelta  # alert if nothing new became available for this long

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame: ...
