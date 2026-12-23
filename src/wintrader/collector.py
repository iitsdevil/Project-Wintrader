"""Local-only, browser-independent collection for spot research."""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from wintrader import (
    backup,
    closing_range,
    futures_monitor,
    learned_range,
    move_log,
    news,
    pressure,
    pulse,
    range_trial,
    studio,
    watch,
)
from wintrader.config import AppConfig
from wintrader.flow import signals
from wintrader.web import summary

log = logging.getLogger(__name__)


def book(data: dict[str, Any]) -> tuple[float, float, float, float]:
    bids, asks = ([[float(p), float(q)] for p, q in data[k]] for k in ("bids", "asks"))
    if (
        not bids
        or not asks
        or any(not math.isfinite(x) or x <= 0 for level in bids + asks for x in level)
    ):
        raise ValueError("Invalid depth")
    bid, ask = max(p for p, q in bids), min(p for p, q in asks)
    if bid >= ask:
        raise ValueError("Crossed depth")
    b, a = sum(q for p, q in bids), sum(q for p, q in asks)
    return bid, ask, 20000 * (ask - bid) / (ask + bid), (b - a) / (b + a)


def depth(db: Path, pair: str) -> None:
    response = requests.get(
        "https://api.binance.com/api/v3/depth", params={"symbol": pair, "limit": "20"}, timeout=5
    )
    response.raise_for_status()
    data = response.json()
    received = time.time()
    values = book(data)
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS depth(pair TEXT, seen REAL,
        seq INTEGER,bid REAL,ask REAL,spread_bp REAL,imbalance REAL,
        PRIMARY KEY(pair,seq))""")
        con.execute(
            "INSERT OR IGNORE INTO depth VALUES(?,?,?,?,?,?,?)",
            (pair, received, int(data["lastUpdateId"]), *values),
        )
        con.execute("""CREATE TABLE IF NOT EXISTS walls(pair TEXT,seen REAL,
            seq INTEGER,bid REAL,bs REAL,ask REAL,asize REAL,PRIMARY KEY(pair,seq))""")
        con.execute("CREATE INDEX IF NOT EXISTS walls_time ON walls(pair,seen)")
        con.execute("CREATE INDEX IF NOT EXISTS depth_time ON depth(pair,seen)")
        con.execute(
            "INSERT OR IGNORE INTO walls VALUES(?,?,?,?,?,?,?)",
            (pair,received,int(data["lastUpdateId"]),*pressure.largest(data["bids"]),
             *pressure.largest(data["asks"])),
        )


def forecast(db: Path, pair: str, h: str) -> None:
    step = pulse.STEPS[h]
    rows = summary.fetch_candles(pair, h, pulse.WINDOW + 28, timeout_s=5, flow=True)
    call = pulse.snapshot(rows, pair, h, db)
    bars = pd.DataFrame(rows).set_index("time")
    bars.index += step
    bars = bars.loc[: call["origin"]]
    if h == "1m":
        with sqlite3.connect(db) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS minute_flow(
                pair TEXT,origin INTEGER,issued REAL,imbalance REAL,PRIMARY KEY(pair,origin))""")
            last = bars.iloc[-1]
            if last.volume > 0 and 0 <= last.buy <= last.volume:
                con.execute(
                    "INSERT OR IGNORE INTO minute_flow VALUES(?,?,?,?)",
                    (pair,call["origin"],time.time(),float(2*last.buy/last.volume-1)),
                )
            con.execute("""CREATE TABLE IF NOT EXISTS closes(pair TEXT,t INTEGER,
                         price REAL, PRIMARY KEY(pair,t))""")
            con.executemany(
                "INSERT OR IGNORE INTO closes VALUES(?,?,?)",
                [(pair, int(t), v) for t, v in bars.close.items()],
            )
    if not bars.index.to_series().diff().iloc[1:].eq(step).all():
        raise ValueError("History gap")
    try:
        range_trial.record(db, pair, h, bars.close, call["origin"])
    except Exception:
        log.exception("Range trial unavailable for %s %s", pair, h)
    try:
        learned_range.record(db, pair, h, bars, call["origin"])
    except Exception:
        log.exception("Learned range unavailable for %s %s", pair, h)
    if h == "5m":
        try:
            closing_range.record(db, pair, bars.close, call["origin"])
        except Exception:
            log.exception("Tightening range unavailable for %s", pair)
    try:
        studio.record(db,pair,h,bars)
    except Exception:
        log.exception("Shadow recorder unavailable for %s %s",pair,h)
    try:
        watch.record(db,pair,h,bars)
    except Exception:
        log.exception("Move watch unavailable for %s %s", pair,h)
    save_flow(db, pair, h, bars, call)
    leader = None
    if pair != "BTCUSDT":
        btc = summary.fetch_candles("BTCUSDT", h, pulse.WINDOW + 28, timeout_s=5, flow=True)
        leader = pd.DataFrame(btc).set_index("time").close
        leader.index += step
    move_log.record(db, pair, h, bars, leader)


def save_flow(db: Path, pair: str, h: str, bars: pd.DataFrame, call: dict[str, Any]) -> None:
    features = signals(bars).iloc[-1]
    if features.isna().any():
        # Illiquid pairs can have zero-volume candles. Keep the price-only call.
        return
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS shadow(pair TEXT,horizon TEXT,
          origin INTEGER,issued REAL,flow REAL,liquidity REAL,joint REAL,
          imbalance REAL,thin INTEGER,PRIMARY KEY(pair,horizon,origin))""")
        con.execute(
            "INSERT OR IGNORE INTO shadow VALUES(?,?,?,?,?,?,?,?,?)",
            (
                pair,
                h,
                call["origin"],
                time.time(),
                features.flow,
                features.liquidity,
                features.joint,
                features.imbalance,
                int(features.thin),
            ),
        )


def run(cfg: AppConfig, stop: threading.Event) -> None:
    db = cfg.data.data_dir / "pulse.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    pairs = [summary.exchange_pair(s) for s in cfg.data.symbols]
    jobs: list[tuple[float, Any, tuple[Any, ...]]] = [
        (cfg.news.refresh_minutes * 60, news.collect, (cfg,)),
        (3600, backup.site_snapshot, (db, cfg.ops.backup.dir / "recorder")),
    ]
    threading.Thread(target=futures_monitor.stream,args=(db,pairs,stop),daemon=True).start()
    for pair in pairs:
        jobs.append((60, futures_monitor.collect, (db,pair)))
        jobs.append((30, depth, (db, pair)))
        jobs.extend((step, forecast, (db, pair, h)) for h, step in pulse.STEPS.items())

    def execute(func: Any, args: tuple[Any, ...]) -> bool:
        try:
            func(*args)
            return True
        except Exception:
            log.exception("Collection failed for %s", func.__name__)
            return False

    due = [0.0] * len(jobs)
    active: dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        while not stop.wait(0.25):
            now = time.time()
            for i, (step, func, args) in enumerate(jobs):
                if i in active:
                    if not active[i].done():
                        continue
                    if not active.pop(i).result():
                        due[i] = min(due[i], now + 5)
                if now >= due[i]:
                    due[i] = (int(now) // step + 1) * step + 1
                    active[i] = pool.submit(execute, func, args)
