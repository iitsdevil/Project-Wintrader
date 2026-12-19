"""Daily history of crypto news coverage, sampled from GDELT's raw files, for the
news-and-volatility study (``research --step news_history``).

GDELT's free search API refused every request on 2026-12-14, and its full raw history
(one file per 15 minutes) is far too large to download for five years. So this takes
ONE 15-minute file per day, at a fixed time (the batch ending 16:00 UTC, a busy news
hour), and counts the crypto articles in it. That is a noisy but consistent daily
reading of how much the news is talking about crypto.

Point in time: the batch [15:45, 16:00) is published at 16:00 and is treated as known
from 16:15 UTC that day. The series is stored like any other feed
(``series/gdelt/crypto_news_sample/GLOBAL``) and joined to the bars on that time.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader.config import AppConfig
from wintrader.research.news_events import CRYPTO_TERMS, file_counts
from wintrader.store.base import Store, dataset_id, stamp

log = logging.getLogger(__name__)
DATASET = dataset_id("series", "gdelt", "crypto_news_sample")
SAMPLE_TIME = pd.Timedelta(hours=16)  # the file stamped 16:00 UTC each day
KNOWN_AFTER = pd.Timedelta(minutes=15)


def sample_stamps(start: str, end: str) -> pd.DatetimeIndex:
    days = pd.date_range(start, end, freq="D", tz="UTC", inclusive="left")
    return days + SAMPLE_TIME


def build(cfg: AppConfig, store: Store, start: str, end: str, workers: int = 4) -> pd.DataFrame:
    """Download (or read from cache) one file per day and store the daily counts."""
    cache = Path(cfg.data.reports_dir) / "gdelt_cache"
    stamps = sample_stamps(start, end)
    specs = {"crypto": CRYPTO_TERMS}
    done = 0

    def one(t: pd.Timestamp) -> dict[str, float]:
        nonlocal done
        out = file_counts(t, specs, cache)
        done += 1
        if done % 100 == 0:
            log.info("GDELT sample: %d of %d files", done, len(stamps))
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, stamps))
    frame = pd.DataFrame(rows, index=stamps)
    frame = frame.rename(columns={"all": "news_all", "crypto": "news_crypto",
                                  "crypto_tone": "news_crypto_tone"})
    frame = frame.dropna(subset=["news_all"])
    frame = frame[frame["news_all"] > 0]
    frame["news_crypto_share"] = frame["news_crypto"] / frame["news_all"]
    # event time = the sample's batch start, known after publication plus a margin
    frame.index = frame.index - pd.Timedelta(minutes=15)
    stored = stamp(frame.astype(float), frame.index + pd.Timedelta(minutes=15) + KNOWN_AFTER,
                   "gdelt")
    added = store.upsert(DATASET, stored)
    missing = len(stamps) - len(frame)
    log.info("GDELT sample: %d days stored (%d new), %d days without a file", len(frame),
             added, missing)
    return frame.replace([np.inf, -np.inf], np.nan)
