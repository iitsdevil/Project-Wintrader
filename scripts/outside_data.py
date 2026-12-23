"""Download the options index for the outside-information range test. Development period only."""

import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/outside/dvol_btc_1h.parquet"
URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
HOUR = 3600
START = 1_616_544_000  # 2021-03-24, when the index begins
LOCK = 1_771_027_200  # 2026-02-14 00:00 UTC: nothing from here on is requested


def fetch(session: requests.Session, start: int, end: int) -> list[list[float]]:
    """Candles that open from ``start`` up to, not including, ``end``."""
    if end > LOCK:
        raise ValueError("The locked period must not be requested")
    rows: list[list[float]] = []
    last = (end - 1) * 1000
    while True:
        reply = session.get(URL, timeout=30, params={
            "currency": "BTC", "resolution": "3600", "start_timestamp": start * 1000,
            "end_timestamp": last})
        reply.raise_for_status()
        result = reply.json()["result"]
        rows += result["data"]
        if not result.get("continuation") or result["continuation"] < start * 1000:
            return rows
        last = result["continuation"]


def main() -> None:
    rows: list[list[float]] = []
    with requests.Session() as session:
        for start in range(START, LOCK, 900 * HOUR):
            rows += fetch(session, start, min(start + 900 * HOUR, LOCK))
            time.sleep(0.15)
    frame = pd.DataFrame(rows, columns=["open_ms", "open", "high", "low", "close"])
    # Indexed by close time: a candle is known only once its hour is over.
    frame["closed"] = (frame.open_ms // 1000 + HOUR).astype("int64")
    frame = frame.drop_duplicates("closed").set_index("closed").sort_index()
    frame = frame.loc[frame.index <= LOCK, ["open", "high", "low", "close"]].astype(float)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT)
    grid = range(int(frame.index[0]), int(frame.index[-1]) + 1, HOUR)
    print(len(frame), "hours,", len(grid) - len(frame), "missing,",
          pd.to_datetime(frame.index[[0, -1]], unit="s", utc=True).tolist())
    print(frame.close.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
