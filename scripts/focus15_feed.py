"""Read only closed public Binance spot minutes into an isolated desktop cache."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from wintrader.surge import PAIRS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/focus15-forward"
FIRST = int(datetime(2026, 11, 15, tzinfo=UTC).timestamp())
HISTORY = 36 * 86400
API = "https://api.binance.com/api/v3"
STEP = 900


def parse(rows, start, end):
    records = []
    for row in rows:
        ms = int(row[0])
        if ms != 1000 * (start + 60 * len(records)) or int(row[6]) != ms + 59999 or ms >= end * 1000:
            raise ValueError("Unexpected or missing minute")
        high, low, close, volume, quote, buy = (float(row[k]) for k in (2, 3, 4, 5, 7, 9))
        if not (
            0 < low <= close <= high and 0 <= buy <= volume + 1e-8 and volume >= 0 and quote >= 0
        ):
            raise ValueError("Invalid OHLCV")
        records.append((high, low, close, volume, quote, buy))
    if not records or not np.isfinite(records).all():
        raise ValueError("Unavailable or invalid klines")
    index = pd.date_range(
        pd.Timestamp(start + 60, unit="s", tz="UTC"), periods=len(records), freq="min"
    )
    return pd.DataFrame(
        records, index=index, columns=["high", "low", "close", "volume", "quote", "buy"]
    )


class Feed:
    def __init__(self):
        self.sessions = {p: requests.Session() for p in PAIRS}
        self.cache = {}
        OUT.mkdir(parents=True, exist_ok=True)

    def update(self, pair, end):
        start = max(FIRST, end - HISTORY)
        if end % 60 or end <= start or end > time.time():
            raise ValueError("Unsafe time range")
        path = OUT / f"{pair}.parquet"
        old = self.cache.get(pair)
        if old is None and path.exists():
            old = pd.read_parquet(path)
        parts = []
        if old is not None:
            old = old.loc[
                (old.index > pd.Timestamp(start, unit="s", tz="UTC"))
                & (old.index <= pd.Timestamp(end, unit="s", tz="UTC"))
            ]
            if not old.empty and int(old.index[0].timestamp()) == start + 60:
                parts.append(old)
                start = int(old.index[-1].timestamp())
        while start < end:
            stop = min(start + 60000, end)
            response = self.sessions[pair].get(
                API + "/klines",
                params=dict(
                    symbol=pair,
                    interval="1m",
                    startTime=start * 1000,
                    endTime=stop * 1000 - 1,
                    limit=1000,
                ),
                timeout=(3, 5),
            )
            response.raise_for_status()
            page = parse(response.json(), start, stop)
            parts.append(page)
            start = int(page.index[-1].timestamp())
        frame = pd.concat(parts) if len(parts) > 1 else parts[0]
        if not frame.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
            raise ValueError("Non-contiguous cache")
        self.cache[pair] = frame
        return frame

    def fetch(self, end):
        response = self.sessions[PAIRS[0]].get(API + "/time", timeout=(3, 5))
        response.raise_for_status()
        now = response.json()["serverTime"] / 1000
        if now < end or abs(now - time.time()) > 4:
            raise ValueError("Waiting for exchange clock")
        with ThreadPoolExecutor(max_workers=3) as pool:
            return dict(zip(PAIRS, pool.map(lambda p: self.update(p, end), PAIRS), strict=True))

    def historical_close(self, pair, target):
        """Only for settling a real, still pending forecast after a long outage."""
        if pair not in PAIRS or target - 60 < FIRST or target % STEP or target > time.time():
            raise ValueError("Invalid pending target")
        response = self.sessions[pair].get(
            API + "/klines",
            params=dict(
                symbol=pair,
                interval="1m",
                startTime=(target - 60) * 1000,
                endTime=target * 1000 - 1,
                limit=1,
            ),
            timeout=(3, 5),
        )
        response.raise_for_status()
        return float(parse(response.json(), target - 60, target).close.iloc[0])

    def save(self):
        for pair, data in self.cache.items():
            path = OUT / f"{pair}.parquet"
            tmp = path.with_suffix(".tmp")
            data.to_parquet(tmp)
            tmp.replace(path)


if __name__ == "__main__":
    feed = Feed()
    frames = feed.fetch(int(time.time() - 2) // 60 * 60)
    feed.save()
    for pair, frame in frames.items():
        print(pair, len(frame), frame.index.min(), frame.index.max())
