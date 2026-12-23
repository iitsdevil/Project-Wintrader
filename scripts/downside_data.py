"""Closed spot seconds for the downside replay. No access to live services or ledgers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from checkpoint_data import COLS, DAYS, FIELDS, PAIRS, START, STOP, get

CACHE = Path("reports/downside")
OUT = Path("results/downside")
FIRST = 1797804000
LAST = FIRST + 9 * 900
WINDOWS = {"four": (START, STOP), "seven": (FIRST, LAST), "followup": (LAST, 1797843600)}
SPAN = 190


def origins(name):
    # No desktop calls at 04:00 UTC. Never reconstruct unissued forecasts.
    return [t for t in range(*WINDOWS[name], 900) if t != 1797825600]


def checked(x, origin, n, scale):
    stamp = (origin + np.arange(n, dtype=np.int64)) * scale
    if not (np.array_equal(x.timestamp, stamp) and np.array_equal(x.end, stamp + scale - 1)):
        raise ValueError("Unaligned or incomplete seconds")
    if not (
        np.isfinite(x.values).all() and x.close.between(x.low, x.high).all() and x.low.gt(0).all()
    ):
        raise ValueError("Invalid OHLC")
    use = np.arange(n) % 900 < SPAN
    frame = x.loc[use, ["high", "low", "close"]].copy()
    frame.index = pd.to_datetime(stamp[use] // scale + 1, unit="s", utc=True)
    return frame


def fetch(job):
    p, day = job
    if day not in WINDOWS and day not in DAYS:
        raise ValueError("Unexpected date")
    label = day if day in WINDOWS else day.strftime("%Y-%m-%d")
    path = CACHE / f"{p}-{label}.parquet"
    if path.is_file():
        return
    if day in WINDOWS:
        parts = []
        for t in origins(day):
            params = dict(
                symbol=p, interval="1s", startTime=t * 1000, endTime=(t + SPAN) * 1000 - 1, limit=SPAN
            )
            response = get("https://api.binance.com/api/v3/klines", params=params)
            frame = pd.DataFrame(response.json())[COLS].set_axis(FIELDS, axis=1).astype(float)
            parts.append(checked(frame, t, SPAN, 1000))
        rows = pd.concat(parts)
    else:
        key = f"{p}-1s-{label}"
        url = f"https://data.binance.vision/data/spot/daily/klines/{p}/1s/{key}.zip"
        with ZipFile(BytesIO(get(url).content)) as archive, archive.open(key + ".csv") as stream:
            frame = pd.read_csv(stream, header=None, usecols=COLS).set_axis(FIELDS, axis=1)
        rows = checked(frame, int(day.timestamp()), 86400, 1000000)
    rows.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    days = ("followup",) if args.followup else ("seven", "four", *DAYS)
    jobs = [(p, d) for d in days for p in PAIRS]
    with ThreadPoolExecutor(3) as pool:
        for n, _ in enumerate(pool.map(fetch, jobs), 1):
            if n % 12 == 0 or n in (3, 6, len(jobs)):
                print(n, len(jobs), flush=True)
