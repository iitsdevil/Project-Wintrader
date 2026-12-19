"""Public Binance spot partial-depth snapshots and aggressive trades, in memory only."""

import json
import logging
import math
import threading
import time
from collections import deque
from statistics import fmean

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from wintrader.surge import PAIRS

URL = "wss://stream.binance.com:443/stream?streams=" + "/".join(
    p.lower() + "@" + s for p in PAIRS for s in ("depth20", "aggTrade")
)


def positive(x):
    v = float(x)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("Invalid price or quantity")
    return v


def depth(d):
    bids, asks = ([[positive(p), positive(q)] for p, q in d[key]] for key in ("bids", "asks"))
    if len(bids) != 20 or len(asks) != 20 or bids[0][0] >= asks[0][0]:
        raise ValueError("Incomplete or crossed book")
    for side, sign in [(bids, -1), (asks, 1)]:
        if any((b[0] - a[0]) * sign <= 0 for a, b in zip(side, side[1:], strict=False)):
            raise ValueError("Unordered levels")

    def amount(side):
        return sum(p * q for p, q in side)

    return (
        amount(bids),
        amount(asks),
        amount(bids[:5]),
        amount(asks[:5]),
        20000 * (asks[0][0] - bids[0][0]) / (asks[0][0] + bids[0][0]),
    )


class Tape:
    def __init__(self):
        self.books = deque(maxlen=150)
        self.trades = deque(maxlen=200000)
        self.last_id = None
        self.gap = 0.0
        self.update = -1

    def add(self, kind, d, now):
        if kind == "depth20":
            update = int(d["lastUpdateId"])
            if update < self.update:
                raise ValueError("Reversed book")
            self.update = update
            self.books.append((now, *depth(d)))
            return
        if kind != "aggTrade" or type(d["m"]) is not bool:
            raise ValueError("Unexpected trade")
        ident = int(d["a"])
        if self.last_id is not None:
            if ident <= self.last_id:
                return
            if ident != self.last_id + 1:
                self.gap = now
        self.last_id = ident
        signed = positive(d["p"]) * positive(d["q"]) * (-1 if d["m"] else 1)
        self.trades.append((now, int(d["T"]) / 1000, signed))
        while self.trades and self.trades[0][0] < now - 140:
            self.trades.popleft()

    def snapshot(self, origin):
        end = origin - 4
        start = end - 60
        books = [r for r in self.books if start <= r[0] < end]
        trades = [v for arrival, t, v in self.trades if arrival < end and start <= t < end]
        times = [start, *[r[0] for r in books], end]
        gap = max(b - a for a, b in zip(times, times[1:], strict=False))
        ok = (
            len(books) >= 45
            and gap <= 4
            and self.gap < start
            and len(trades) >= 3
            and (len(self.trades) < self.trades.maxlen or self.trades[0][0] < start)
        )
        result = dict(
            usable=ok,
            samples=len(books),
            trades=len(trades),
            gap=gap,
            buy=sum(v for v in trades if v > 0),
            sell=-sum(v for v in trades if v < 0),
        )
        if books:
            result.update(
                bid20=fmean(r[1] for r in books),
                ask20=fmean(r[2] for r in books),
                spread_bps=fmean(r[5] for r in books),
                book=fmean((r[1] - r[2]) / (r[1] + r[2]) for r in books),
                near=fmean((r[3] - r[4]) / (r[3] + r[4]) for r in books),
            )
        total = result["buy"] + result["sell"]
        result["flow"] = sum(trades) / total if total else 0.0
        return result


def adjusted(p, signal):
    """Bounded heuristic on log odds. This score has not been calibrated."""
    if not signal["usable"]:
        return p
    book = (signal["near"] + signal["book"]) * 0.5
    flow = signal["flow"] * min(1.0, signal["trades"] / 20)
    shift = 0.85 * book * flow + 0.25 * (abs(book) + abs(flow) - 0.5)
    return p / (p + (1 - p) * math.exp(-shift))


class Stream:
    def __init__(self):
        self.lock = threading.Lock()
        self.tapes = {p: Tape() for p in PAIRS}
        self.active = False
        self.last = 0.0

    def snapshot(self, origin):
        with self.lock:
            return {p: t.snapshot(origin) for p, t in self.tapes.items()}

    def listen(self):
        delay = 1
        while True:
            try:
                with connect(URL, open_timeout=8, close_timeout=2) as ws:
                    with self.lock:
                        self.tapes = {p: Tape() for p in PAIRS}
                        self.active = True
                    while True:
                        msg = json.loads(ws.recv(timeout=8))
                        now = time.time()
                        symbol, kind = msg["stream"].split("@")
                        pair = symbol.upper()
                        d = msg["data"]
                        if d.get("s", pair) != pair:
                            raise ValueError("Wrong symbol")
                        with self.lock:
                            self.tapes[pair].add(kind, d, now)
                            self.last = now
                        delay = 1
            except (WebSocketException, OSError, ValueError, KeyError, TypeError, IndexError):
                self.active = False
                logging.exception("Reconnecting public spot streams")
                time.sleep(delay)
                delay = min(60, delay * 2)
