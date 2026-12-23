"""Fixed development windows for public Binance USD-M derivative inputs."""

import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pandas as pd
import requests

ROOT = Path("data/futures_check")
LOCAL = threading.local()


def jobs():
    for start, end, pairs in [
        ("2024-01-01", "2024-03-31", ["BTCUSDT", "SOLUSDT"]),
        ("2025-10-01", "2025-12-31", ["BTCUSDT", "SOLUSDT", "JUPUSDT"]),
    ]:
        for date in pd.date_range(start, end):
            for pair in pairs:
                if date.day == 1:
                    yield pair, "fundingRate", date.strftime("%Y-%m")
                yield pair, "metrics", date.strftime("%Y-%m-%d")
                if date.year == 2024 or date.day == 1:
                    yield pair[:-1] + "_PERP", "liquidationSnapshot", date.strftime("%Y-%m-%d")


def fetch(job):
    p, k, date = job
    name = f"{p}-{k}-{date}.zip"
    freq = "monthly" if k == "fundingRate" else "daily"
    market = "cm" if k == "liquidationSnapshot" else "um"
    url = f"https://data.binance.vision/data/futures/{market}/{freq}/{k}/{p}/{name}"
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    file = ROOT / name
    for _ in range(3):
        try:
            if file.exists() and file.with_suffix(".sha256").exists():
                if sha256(file.read_bytes()).hexdigest() == file.with_suffix(".sha256").read_text():
                    return name, "ok"
            check = LOCAL.client.get(url + ".CHECKSUM", timeout=12)
            if check.status_code == 404:
                return name, "missing"
            check.raise_for_status()
            digest = check.text.split()[0]
            raw = LOCAL.client.get(url, timeout=15)
            raw.raise_for_status()
            if sha256(raw.content).hexdigest() == digest:
                file.write_bytes(raw.content)
                file.with_suffix(".sha256").write_text(digest)
                return name, "ok"
        except (requests.RequestException, IndexError):
            continue
    return name, "failed"


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(8) as pool:
        data = []
        for item in pool.map(fetch, jobs()):
            data.append(item)
            if len(data) % 100 == 0:
                print(len(data), flush=True)
    pd.DataFrame(data, columns=["name", "status"]).to_csv(ROOT / "manifest.csv", index=False)
