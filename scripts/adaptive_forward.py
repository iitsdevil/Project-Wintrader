"""Prospective-only WinTrader interval experiment; isolated from the running site.

Initialize the protocol, run the standalone collector explicitly, then score
once the frozen 56-day UTC window ends. No API key, scheduler, live-db access,
orders, forecast changes, or historic scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from adaptive_check import PAIRS, ROOT, adaptive_range, projection, pulse

DAY = 86400
DAYS = 56
CUTOFF = int(datetime(2026, 11, 15, tzinfo=UTC).timestamp())
TIMELY = 10
APP_ID = 0x57414631
DB_NAME = "adaptive-forward.sqlite"
ENDPOINT = "https://api.binance.com/api/v3/klines"
CELLS = tuple((pair, h) for pair in PAIRS for h in pulse.STEPS)
CADENCE = 60
SCHEMA = """
CREATE TABLE protocol (
    id INTEGER PRIMARY KEY CHECK (id=1),
    registered REAL NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    fingerprint TEXT NOT NULL
);
CREATE TABLE issued (
    pair TEXT NOT NULL, horizon TEXT NOT NULL, origin INTEGER NOT NULL,
    target INTEGER NOT NULL, issued REAL NOT NULL, price REAL NOT NULL,
    old_lo REAL NOT NULL, old_hi REAL NOT NULL, new_lo REAL NOT NULL, new_hi REAL NOT NULL,
    PRIMARY KEY(pair,horizon,origin),
    CHECK (origin<=issued AND issued<target AND issued-origin<=10),
    CHECK (price>0 AND old_lo>0 AND old_lo<=old_hi AND new_lo>0 AND new_lo<=new_hi)
);
CREATE TABLE resolved (
    pair TEXT NOT NULL, horizon TEXT NOT NULL, target INTEGER NOT NULL,
    received REAL NOT NULL, price REAL NOT NULL,
    PRIMARY KEY(pair,horizon,target),
    CHECK (target<=received AND received-target<=10 AND price>0)
);
"""


def fingerprint() -> str:
    sha = hashlib.sha256()
    for path in (
        Path(__file__),
        ROOT / "scripts" / "adaptive_check.py",
        ROOT / "src" / "wintrader" / "projection.py",
        ROOT / "src" / "wintrader" / "pulse.py",
    ):
        sha.update(hashlib.sha256(path.read_bytes()).digest())
    sha.update(f"{np.__version__}/{pd.__version__}".encode())
    return sha.hexdigest()


def eligible_cells(start: int) -> tuple[tuple[str, str], ...]:
    # Validate the oldest bar OPEN, not its close: it must be wholly post-lock.
    return tuple(cell for cell in CELLS if start - 722 * pulse.STEPS[cell[1]] >= CUTOFF)


def initialize_db(con: sqlite3.Connection, registered: float, proof: str) -> tuple[int, int]:
    start = (int(registered) // DAY + 1) * DAY
    if not eligible_cells(start):
        raise ValueError("No horizons have a wholly post-lock 722-bar history")
    end = start + DAYS * DAY
    with con:
        con.execute(f"PRAGMA application_id={APP_ID}")
        con.executescript(SCHEMA)
        for table in ("protocol", "issued", "resolved"):
            for action in ("UPDATE", "DELETE"):
                con.execute(
                    f"CREATE TRIGGER {table}_{action} BEFORE {action} ON {table}"
                    " BEGIN SELECT RAISE(ABORT, 'Research rows are immutable'); END"
                )
        con.execute("INSERT INTO protocol VALUES (1,?,?,?,?)", (registered, start, end, proof))
    return start, end


def check_path(path: Path) -> Path:
    if path.name != DB_NAME or path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError(f"Use a separate, unlinked file named {DB_NAME}")
    return path.resolve()


def load_protocol(con: sqlite3.Connection, proof: str) -> tuple[int, int]:
    if con.execute("PRAGMA application_id").fetchone()[0] != APP_ID:
        raise ValueError("Not a WinTrader adaptive-forward database")
    record = con.execute("SELECT registered, start, end, fingerprint FROM protocol").fetchone()
    if record is None:
        raise ValueError("Protocol missing")
    registered, start, end, actual = record
    if actual != proof:
        raise ValueError("Frozen code or NumPy/pandas version changed; cannot continue this run")
    if (
        start != (int(registered) // DAY + 1) * DAY
        or not eligible_cells(start)
        or end != start + DAYS * DAY
    ):
        raise ValueError("Invalid protocol dates")
    return int(start), int(end)


def closed_candles(payload: list, step: int, now: float) -> pd.DataFrame:
    rows = {}
    for tick in payload:
        opened, last_ms = int(tick[0]), int(tick[6])
        close_ms = last_ms + 1
        if close_ms - opened != step * 1000 or close_ms % (step * 1000):
            raise ValueError("Unexpected exchange timestamps")
        end = close_ms // 1000
        if end > now:
            continue
        if opened < CUTOFF * 1000:
            raise ValueError("Received a candle outside the allowed time range")
        op, hi, lo, close, vol = map(float, tick[1:6])
        if not (
            all(map(math.isfinite, (op, hi, lo, close, vol)))
            and 0 < lo <= min(op, close)
            and max(op, close) <= hi
            and vol >= 0
        ):
            raise ValueError("Invalid OHLCV")
        if end in rows:
            raise ValueError("Duplicate close")
        rows[end] = {"high": hi, "low": lo, "close": close, "volume": vol}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def fetch(pair: str, h: str, origin: int) -> tuple[float, pd.DataFrame]:
    # Set both bounds: no locked or in-progress candles, even if the feed has gaps.
    oldest_open = origin - 722 * pulse.STEPS[h]
    if oldest_open < CUTOFF:
        raise ValueError("Insufficient post-lock warm-up")
    query = dict(symbol=pair, interval=h, startTime=oldest_open * 1000,
                 endTime=origin * 1000 - 1, limit=722)
    url = f"{ENDPOINT}?{urlencode(query)}"
    with urlopen(url, timeout=4) as response:
        payload = json.load(response)
        received = time.time()
    if not isinstance(payload, list):
        raise ValueError("Unexpected exchange response")
    return received, closed_candles(payload, pulse.STEPS[h], received)


def store_observation(
    con: sqlite3.Connection,
    cell: tuple[str, str],
    window: tuple[int, int],
    origin: int,
    received: float,
    bars: pd.DataFrame,
    clock=time.time,
) -> bool:
    pair, h = cell
    step = pulse.STEPS[h]
    start, end = window
    if not (
        cell in eligible_cells(start) and origin % step == 0 and start <= origin <= end
        and origin <= received <= origin + TIMELY and origin in bars.index
    ):
        return False
    price = float(bars.loc[origin, "close"])
    if not (math.isfinite(price) and price > 0):
        raise ValueError("Invalid exact close")
    # Settle now, even if a prediction cannot be made on today's incomplete history.
    if start < origin:
        with con:
            con.execute(
                "INSERT OR IGNORE INTO resolved VALUES (?,?,?,?,?)",
                (pair, h, origin, received, price),
            )
    if origin == end or con.execute(
        "SELECT 1 FROM issued WHERE pair=? AND horizon=? AND origin=?", (*cell, origin)
    ).fetchone():
        return False
    history = bars.loc[:origin].tail(722)
    first = origin - 721 * step
    if first - step < CUTOFF or history.index.tolist() != list(range(first, origin + 1, step)):
        return False
    baseline = projection.predict(history)
    low, high = adaptive_range(history.close)
    with con:
        issued = clock()
        if not received <= issued <= origin + TIMELY:
            return False
        result = con.execute(
            "INSERT OR IGNORE INTO issued VALUES (?,?,?,?,?,?,?,?,?,?)",
            (pair, h, origin, origin + step, issued, price, baseline["lower"],
             baseline["upper"], float(low), float(high)),
        )
    return result.rowcount == 1


def collect(con: sqlite3.Connection, window: tuple[int, int]) -> None:
    start, end = window
    recorded = set()
    cells = eligible_cells(start)
    with ThreadPoolExecutor(max_workers=len(cells)) as pool:
        while time.time() <= end + TIMELY:
            now = time.time()
            origin = int(now) // CADENCE * CADENCE
            if start <= origin and origin + 1 <= now <= origin + 5:
                jobs = {
                    pool.submit(fetch, *cell, origin): cell
                    for cell in cells
                    if origin % pulse.STEPS[cell[1]] == 0 and cell not in recorded
                }
                recorded.update(jobs.values())
                for future in as_completed(jobs):
                    pair, h = jobs[future]
                    try:
                        received, bars = future.result()
                        store_observation(con, (pair, h), window, origin, received, bars)
                    except (OSError, ValueError, sqlite3.Error) as exc:
                        print(f"{stamp(origin)} {pair}/{h}: missing observation ({exc})", flush=True)
                if jobs:
                    print(f"{stamp(origin)} processed {len(jobs)} cells", flush=True)
            wake = min(max(origin + CADENCE + 1, start + 1), end + TIMELY + 1)
            if now < origin + 1 and origin >= start:
                time.sleep(max(0.01, origin + 1 - time.time()))
            else:
                time.sleep(max(0.01, wake - time.time()))
                recorded.clear()


def interval(lo: float, hi: float, price: float, y: float) -> tuple[float, int, float]:
    return (
        (hi - lo + 10 * (max(lo - y, 0) + max(y - hi, 0))) / price,
        int(lo <= y <= hi),
        (hi - lo) / price * 10_000,
    )


def assess(con: sqlite3.Connection, window: tuple[int, int], now: float) -> dict:
    start, end = window
    if now <= end + TIMELY:
        raise ValueError(f"Score is sealed until {stamp(end + TIMELY)}")
    scope = eligible_cells(start)
    cell_ix = {cell: n for n, cell in enumerate(scope)}
    # UTC days are shared across all eligible cells to retain cross-asset dependence.
    days = np.zeros((DAYS, len(scope), 3))
    coverage_width = np.zeros((len(scope), 2, 2))
    rows = con.execute(
        "SELECT i.pair,i.horizon,i.origin,i.price,i.old_lo,i.old_hi,i.new_lo,i.new_hi,r.price "
        "FROM issued i JOIN resolved r ON i.pair=r.pair AND i.horizon=r.horizon "
        "AND i.target=r.target WHERE i.origin>=? AND i.origin<? "
        "AND i.issued-i.origin BETWEEN 0 AND 10 AND r.received-r.target BETWEEN 0 AND 10",
        (start, end),
    )
    for pair, h, origin, price, old_lo, old_hi, new_lo, new_hi, y in rows:
        if (pair, h) not in cell_ix:
            raise ValueError("Observed cell was not registered")
        i = cell_ix[pair, h]
        d = (origin - start) // DAY
        a, b = interval(old_lo, old_hi, price, y), interval(new_lo, new_hi, price, y)
        days[d, i] += (1, a[0], b[0])
        coverage_width[i] += (a[1:], b[1:])
    totals = days.sum(axis=0)
    expected = np.array([(end - start) // pulse.STEPS[h] for _, h in scope])
    count, old, new = totals.T
    cells = {}
    for i, (pair, h) in enumerate(scope):
        cells[f"{pair}/{h}"] = {
            "matched": int(count[i]), "expected": int(expected[i]),
            "base_score": float(old[i] / count[i]) if count[i] else None,
            "adaptive_score": float(new[i] / count[i]) if count[i] else None,
            "base_coverage": float(coverage_width[i, 0, 0] / count[i]) if count[i] else None,
            "adaptive_coverage": float(coverage_width[i, 1, 0] / count[i]) if count[i] else None,
            "base_width_bp": float(coverage_width[i, 0, 1] / count[i]) if count[i] else None,
            "adaptive_width_bp": float(coverage_width[i, 1, 1] / count[i]) if count[i] else None,
        }
    result = {
        "decision": "insufficient_data",
        "excluded_insufficient_post_lock_warmup": [f"{p}/{h}" for p, h in CELLS if (p, h) not in scope],
        "cells": cells,
    }
    if not ((count >= 0.8 * expected).all() and (old > 0).all()):
        return result

    # Fixed seed, moving 7-day blocks of whole days; equal weight per asset/horizon cell.
    gains = 1 - new / old
    rng = np.random.default_rng(203)
    starts = rng.integers(0, DAYS - 7 + 1, size=(4000, DAYS // 7))
    idx = starts[:, :, None] + np.arange(7)
    resampled = days[idx].sum(axis=(1, 2))
    if not (resampled[:, :, 1] > 0).all():
        return result
    boot = (1 - resampled[:, :, 2] / resampled[:, :, 1]).mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    cov = coverage_width[:, 1, 0] / count
    gates = {
        "mean_gain_at_least_2_percent": bool(gains.mean() >= 0.02),
        "bootstrap_lower_positive": bool(low > 0),
        "coverage_75_to_85_percent_in_every_cell": bool(((cov >= 0.75) & (cov <= 0.85)).all()),
        "no_cell_worse_by_over_5_percent": bool((gains >= -0.05).all()),
    }
    result.update(
        decision="candidate_for_independent_review" if all(gates.values()) else "not_validated",
        macro_interval_gain=float(gains.mean()),
        paired_7_day_block_bootstrap_95=[float(low), float(high)],
        gates=gates,
    )
    return result


def stamp(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "collect", "score"))
    parser.add_argument("--db", required=True, type=Path)
    args = parser.parse_args()
    path = check_path(args.db)
    proof = fingerprint()
    if args.command == "init":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        with closing(sqlite3.connect(path)) as con:
            start, end = initialize_db(con, time.time(), proof)
        print(f"Frozen forward study: [{stamp(start)}, {stamp(end)}), code {proof}")
        print("Registered: " + ", ".join(f"{pair}/{h}" for pair, h in eligible_cells(start)))
        for h, step in pulse.STEPS.items():
            if not any(cell[1] == h for cell in eligible_cells(start)):
                first = math.ceil((CUTOFF + 722 * step) / DAY) * DAY
                print(f"Deferred {h}: post-lock warm-up first permits UTC start {stamp(first)}")
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as check:
        window = load_protocol(check, proof)
        if args.command == "score":
            print(json.dumps(assess(check, window, time.time()), indent=2))
            return
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as con:
        if load_protocol(con, proof) != window:
            raise RuntimeError("Study changed")
        print(f"Isolated research collector: [{stamp(window[0])}, {stamp(window[1])})", flush=True)
        collect(con, window)


if __name__ == "__main__":
    main()
