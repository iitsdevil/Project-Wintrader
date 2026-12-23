"""Public spot seconds for a fixed desktop replay. Keep only the first 30 seconds."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

CACHE = Path("reports/checkpoints")
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
START = 1797765300
STOP = START + 40 * 900
DAYS = pd.date_range("2025-01-04", "2026-02-13", freq="13D", tz="UTC")
FIELDS = ["timestamp", "high", "low", "close", "end"]
COLS = [0, 2, 3, 4, 6]


def validate(x, origin, n, scale):
    times = (origin + np.arange(n, dtype=np.int64)) * scale
    if not (np.array_equal(x.timestamp, times) and np.array_equal(x.end, times + scale - 1)):
        raise ValueError("Unaligned public seconds")
    if not (
        np.isfinite(x.values).all() and x.close.between(x.low, x.high).all() and x.low.gt(0).all()
    ):
        raise ValueError("Invalid second candle")
    out = x.loc[np.arange(n) % 900 < 30, ["high", "low", "close"]].copy()
    out.index = pd.to_datetime(times[np.arange(n) % 900 < 30] // scale + 1, unit="s", utc=True)
    return out


def get(url, **kw):
    for i in range(4):
        try:
            response = requests.get(url, timeout=(6, 24), **kw)
            if response.status_code in (418, 429):
                raise RuntimeError("Stop on exchange rate limit")
            response.raise_for_status()
            return response
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2**i)


def download(job):
    p, day = job
    stamp = day.strftime("%Y-%m-%d") if day is not None else "recorded"
    path = CACHE / f"{p}-{stamp}.parquet"
    if path.exists():
        return path
    if day is None:
        parts = []
        for t in range(START, STOP, 900):
            params = dict(
                symbol=p, interval="1s", startTime=t * 1000, endTime=(t + 30) * 1000 - 1, limit=30
            )
            raw = get("https://api.binance.com/api/v3/klines", params=params).json()
            x = pd.DataFrame(raw)[COLS].set_axis(FIELDS, axis=1).astype(float)
            parts.append(validate(x, t, 30, 1000))
        data = pd.concat(parts)
    else:
        if day not in DAYS:
            raise ValueError("Outside development dates")
        key = f"{p}-1s-{stamp}"
        url = f"https://data.binance.vision/data/spot/daily/klines/{p}/1s/{key}.zip"
        with ZipFile(BytesIO(get(url).content)) as archive, archive.open(key + ".csv") as stream:
            x = pd.read_csv(stream, header=None, usecols=COLS).set_axis(FIELDS, axis=1)
        data = validate(x, int(day.timestamp()), 86400, 1000000)
    data.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["recorded", "sample"])
    mode = parser.parse_args().mode
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(p, d) for d in ([None] if mode == "recorded" else DAYS) for p in PAIRS]
    with ThreadPoolExecutor(3) as pool:
        for i, result in enumerate(pool.map(download, jobs)):
            if i % 12 == 0 or i + 1 == len(jobs):
                print(i + 1, len(jobs), result, flush=True)
