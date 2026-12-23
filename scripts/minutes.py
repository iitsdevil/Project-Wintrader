"""Cache checksum-verified Binance spot minutes for the unlocked development period."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pandas as pd
import requests

ROOT = Path("data/minutes")


def fetch(job):
    pair, date = job
    freq = "daily" if len(date) == 10 else "monthly"
    name = f"{pair}-1m-{date}.zip"
    url = f"https://data.binance.vision/data/spot/{freq}/klines/{pair}/1m/{name}"
    dest = ROOT / name
    for _ in range(3):
        try:
            checksum = requests.get(url + ".CHECKSUM", timeout=20)
            checksum.raise_for_status()
            data = dest.read_bytes() if dest.exists() else requests.get(url, timeout=40).content
            if sha256(data).hexdigest() == checksum.text.split()[0]:
                dest.write_bytes(data)
                return
        except (requests.RequestException, IndexError):
            continue
    raise RuntimeError(name)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    dates = list(pd.date_range("2021-01", "2026-01", freq="MS").strftime("%Y-%m"))
    dates += list(pd.date_range("2026-02-01", "2026-02-13").strftime("%Y-%m-%d"))
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                fetch,
                [
                    (p, d)
                    for p in ("BTCUSDT", "SOLUSDT", "JUPUSDT")
                    for d in dates
                    if p != "JUPUSDT" or d >= "2024-01"
                ],
            )
        )
