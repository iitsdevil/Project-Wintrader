"""Daily candles for every Binance USDT pair, delisted ones included, up to 2026-01.

Reads the public archive and writes data/broad/daily.parquet. Files after 2026-01 are
never requested: the final test period starts on 2026-02-14.
Run from the checkout root: python scripts/broad_data.py
"""

from __future__ import annotations

import io
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
ROOT = "data/spot/monthly/klines/"
LAST = "2026-01"
OUT = Path("data/broad")
MONEY = """USDC BUSD TUSD USDP PAX USDS USDSB SUSD DAI UST USTC FDUSD USDE USD1 XUSD BFUSD
    RWUSD RLUSD U FRAX AEUR EUR EURI GBP AUD BKRW KGST PAXG XAUT WBTC WBETH BNSOL BETH""".split()
KNOWN = {"BTC", "ETH", "SOL", "JUP"}  # the first test's coins


def leveraged(coin: str) -> bool:
    return coin not in {"JUP", "SYRUP"} and bool(re.search(r"(UP|DOWN|BULL|BEAR)$", coin))


_local = threading.local()


def get(url: str, params: dict[str, str] | None = None) -> requests.Response:
    """One connection per thread, with patient retries."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    for attempt in range(8):
        try:
            r = _local.session.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(30, 2**attempt))
    raise AssertionError


def listing(prefix: str, tag: str) -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        r = get(LISTING, {"delimiter": "/", "prefix": prefix, "marker": marker})
        got = [g for g in re.findall(rf"<{tag}>([^<]+)</{tag}>", r.text) if g != prefix]
        out += got
        if "<IsTruncated>true" not in r.text or not got:
            return out
        found = re.search(r"<NextMarker>([^<]+)", r.text)
        marker = found.group(1) if found else got[-1]


def month(key: str) -> list[tuple[int, float, float]]:
    """(open time in ms, close, dollar volume) for each day of one file."""
    r = get(FILES + key)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        lines = z.read(z.namelist()[0]).decode().splitlines()
    rows = []
    for line in lines:
        f = line.split(",")
        if f[0].isdigit():
            t = int(f[0])
            rows.append((t // 1000 if t > 10**14 else t, float(f[4]), float(f[7])))
    return rows


def coin_file(coin: str) -> None:
    path = OUT / "coins" / f"{coin}.parquet"
    if path.exists():
        return
    keys = [k for k in listing(f"{ROOT}{coin}USDT/1d/", "Key")
            if (m := re.search(r"-1d-(\d{4}-\d{2})\.zip$", k)) and m.group(1) <= LAST]
    rows = [row for k in keys for row in month(k)]
    df = pd.DataFrame(rows, columns=["t", "close", "volume"]).drop_duplicates("t").sort_values("t")
    df.insert(0, "coin", coin)
    part = path.with_suffix(".tmp")
    df.to_parquet(part)
    part.replace(path)


def main() -> None:
    (OUT / "coins").mkdir(parents=True, exist_ok=True)
    pairs = [p[len(ROOT):].strip("/") for p in listing(ROOT, "Prefix")]
    coins = [p[:-4] for p in pairs if p.endswith("USDT") and p != "USDT"]
    coins = [c for c in coins if c not in MONEY and not leveraged(c)]
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(coin_file, coins))
    df = pd.concat([pd.read_parquet(OUT / "coins" / f"{c}.parquet") for c in coins])
    df["day"] = pd.to_datetime(df.t, unit="ms", utc=True)
    assert df.day.max() < pd.Timestamp("2026-02-01", tz="UTC")
    assert (df.day == df.day.dt.normalize()).all() and (df.close > 0).all()
    new = df.groupby("coin").day.diff().ne(pd.Timedelta("1D"))
    df["part"] = new.groupby(df.coin).cumsum()
    df["name"] = df.coin + df.part.map(lambda n: "" if n == 1 else f"#{n}")
    df[["name", "coin", "day", "close", "volume"]].to_parquet(OUT / "daily.parquet")
    print(f"{df.coin.nunique()} tickers, {df.name.nunique()} coins, {len(df):,} days, "
          f"{df.day.min().date()} to {df.day.max().date()}")


if __name__ == "__main__":
    main()
