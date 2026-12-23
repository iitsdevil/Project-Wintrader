"""Monitoring only. Fetch closed post-lock candles for the fixed comparison."""

import sqlite3
import time

import pandas as pd
import requests
from flow_replay import CFG, OUT, evaluate, records

from wintrader.holdout import holdout_end
from wintrader.pulse import STEPS
from wintrader.web.summary import BINANCE_REST


def recent(pair, until):
    start = int(holdout_end(CFG).timestamp())
    cache = OUT / f"recent-{pair}.parquet"
    parts = []
    if cache.exists():
        parts.append(pd.read_parquet(cache))
        start = int(parts[0].index.max().timestamp())
    with requests.Session() as client:
        while start < until:
            for retry in range(3):
                try:
                    response = client.get(
                        BINANCE_REST,
                        params=dict(
                            symbol=pair,
                            interval="1m",
                            startTime=start * 1000,
                            endTime=until * 1000 - 1,
                            limit=1000,
                        ),
                        timeout=10,
                    )
                    response.raise_for_status()
                    rows = response.json()
                    if not rows:
                        raise ValueError("Missing candles")
                    break
                except (requests.RequestException, ValueError):
                    if retry == 2:
                        raise
                    time.sleep(2)
            frame = pd.DataFrame(rows)[[0, 2, 3, 4, 5, 7, 9]]
            frame.index = pd.to_datetime(frame.pop(0), unit="ms", utc=True) + pd.Timedelta(minutes=1)
            frame.columns = ["high", "low", "close", "volume", "quote", "buy"]
            parts.append(frame.astype(float))
            start = int(frame.index[-1].timestamp())
    data = pd.concat(parts).sort_index().asfreq("min")
    data = data.loc[: pd.Timestamp(until, unit="s", tz="UTC")]
    data.to_parquet(cache)
    return data


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    until = int(time.time() - 3) // 60 * 60
    metrics = []
    for pair in ["BTCUSDT", "SOLUSDT", "JUPUSDT"]:
        data = recent(pair, until)
        print(pair, len(data), flush=True)
        with sqlite3.connect(CFG.data.data_dir / "pulse.sqlite") as con:
            con.execute("""CREATE TABLE IF NOT EXISTS closes(pair TEXT, t INTEGER,
                      price REAL,PRIMARY KEY(pair,t))""")
            con.executemany(
                "INSERT OR IGNORE INTO closes VALUES(?,?,?)",
                [(pair, int(t.timestamp()), v) for t, v in data.close.dropna().items()],
            )
        for h, step in STEPS.items():
            groups = data.resample(pd.Timedelta(seconds=step), closed="right", label="right")
            bars = groups.agg(
                dict(high="max", low="min", close="last", volume="sum", quote="sum", buy="sum")
            )
            bars.loc[groups.close.count() != step // 60] = float("nan")
            f = records(bars)
            if f.empty:
                continue
            f.to_parquet(OUT / f"recent-{pair}-{h}.parquet")
            for days in [1, 7, 28]:
                sub = f.loc[data.index.max() - pd.Timedelta(days=days) :]
                metrics.extend(evaluate(sub, pair, h, f"{days}d"))
    table = pd.DataFrame(metrics)
    table["through_utc"] = pd.Timestamp(until, unit="s", tz="UTC")
    table.to_csv("results/flow_recent.csv", index=False, float_format="%.8f")
