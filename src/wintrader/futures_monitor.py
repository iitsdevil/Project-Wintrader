"""Public USD-M observations. Isolated from all trading decisions."""

import json
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)
BASE = "https://fapi.binance.com/fapi/v1/"


def collect(db: Path, pair: str) -> None:
    for name, endpoint in [("oi", "openInterest"), ("funding", "fundingRate")]:
        try:
            params = {"symbol": pair}
            if name == "funding":
                params["limit"] = "1"
            response = requests.get(BASE + endpoint, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            if name == "funding":
                data = data[-1]
            stamp = int(data["time" if name == "oi" else "fundingTime"])
            value = float(data["openInterest" if name == "oi" else "fundingRate"])
            seen = time.time()
            if (
                data["symbol"] != pair
                or not math.isfinite(value)
                or not 0 <= seen - stamp / 1000 <= (120 if name == "oi" else 32400)
            ):
                raise ValueError("Invalid or stale observation")
            with sqlite3.connect(db) as con:
                con.execute(
                    """CREATE TABLE IF NOT EXISTS futures_ticks(pair TEXT,kind TEXT,
                    stamp INTEGER,seen REAL,value REAL,PRIMARY KEY(pair,kind,stamp))"""
                )
                con.execute(
                    "INSERT OR IGNORE INTO futures_ticks VALUES(?,?,?,?,?)",
                    (pair, name, stamp, seen, value),
                )
        except (requests.RequestException, ValueError, IndexError, KeyError, TypeError):
            log.warning("Unavailable %s for %s", name, pair)


def record(con: sqlite3.Connection, event: dict[str, Any], pairs: list[str], now: float) -> None:
    if event.get("e") != "forceOrder":
        return
    o = event["o"]
    if o["s"] not in pairs or o["S"] not in ("BUY", "SELL"):
        return
    t = int(o["T"])
    value = float(o["ap"]) * float(o["z"])
    if not math.isfinite(value) or value <= 0 or not 0 <= now - t / 1000 <= 60:
        return
    con.execute(
        """CREATE TABLE IF NOT EXISTS forced_orders(pair TEXT,t INTEGER,side TEXT,
        usd REAL,seen REAL,PRIMARY KEY(pair,t,side,usd))"""
    )
    con.execute(
        "INSERT OR IGNORE INTO forced_orders VALUES(?,?,?,?,?)", (o["s"], t, o["S"], value, now)
    )


def stream(db: Path, pairs: list[str], stop: threading.Event) -> None:
    from websockets.sync.client import connect

    while not stop.is_set():
        try:
            with connect(
                "wss://fstream.binance.com/market/ws/!forceOrder@arr", open_timeout=8, close_timeout=2
            ) as ws:
                last = 0.0
                while not stop.is_set():
                    try:
                        event = json.loads(ws.recv(timeout=3))
                    except TimeoutError:
                        event = {}
                    now = time.time()
                    if now - last > 10 or event.get("o", {}).get("s") in pairs:
                        with sqlite3.connect(db) as con:
                            if now - last > 10:
                                con.execute(
                                    "CREATE TABLE IF NOT EXISTS futures_feed(t REAL PRIMARY KEY)"
                                )
                                con.execute("INSERT OR IGNORE INTO futures_feed VALUES(?)", (now,))
                                last = now
                            record(con, event, pairs, now)
        except Exception:
            log.warning("Liquidation stream interrupted", exc_info=True)
            stop.wait(30)


def snapshot(con: sqlite3.Connection, tables: set[str], pair: str, now: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "futures_ticks" in tables:
        for kind, age in [("oi", 150), ("funding", 32400)]:
            row = con.execute(
                "SELECT stamp,value FROM futures_ticks WHERE pair=? AND kind=? "
                "ORDER BY stamp DESC LIMIT 1",
                (pair, kind),
            ).fetchone()
            if row and 0 <= now - row[0] / 1000 <= age:
                out[kind] = dict(at=row[0] / 1000, value=row[1])
    if "futures_feed" in tables:
        t = con.execute("SELECT max(t) FROM futures_feed").fetchone()[0]
        if t and 0 <= now - t < 25:
            out["connected"] = t
    if "forced_orders" in tables:
        out["events"] = [
            dict(side=s, n=n, usd=v)
            for s, n, v in con.execute(
                "SELECT side,count(*),sum(usd) FROM forced_orders WHERE pair=? "
                "AND seen BETWEEN ? AND ? GROUP BY side",
                (pair, now - 3600, now),
            )
        ]
    return out
