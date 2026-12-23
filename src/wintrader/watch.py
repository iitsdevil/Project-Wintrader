"""Record experimental size and direction scores, independent of the Buy decision."""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from wintrader import pulse, surge

ROOT = Path("results") / surge.VERSION
YEAR = 2026


@lru_cache(maxsize=5)
def model(h: str) -> tuple[lgb.Booster, dict[str, Any]]:
    stem = ROOT / f"{h}-{YEAR}"
    return lgb.Booster(model_file=str(stem.with_suffix(".txt"))), json.loads(
        stem.with_suffix(".json").read_text(encoding="utf8")
    )


def record(db: Path, pair: str, h: str, bars: pd.DataFrame) -> None:
    origin = int(bars.index[-1])
    step = pulse.STEPS[h]
    if pair not in surge.PAIRS or pd.Timestamp(origin, unit="s", tz="UTC").year != YEAR:
        return
    if not (ROOT / f"{h}-{YEAR}.txt").exists():
        return
    chunk = bars.tail(49)
    if len(chunk) < 49 or not chunk.index.to_series().diff().iloc[1:].eq(step).all():
        return
    if ((chunk.buy < 0) | (chunk.buy > chunk.volume)).any():
        return
    x = surge.features(chunk, pair)
    if x.empty:
        return
    booster, gates = model(h)
    threshold = gates[pair]["model"]
    p = np.asarray(booster.predict(x, validate_features=True, num_threads=1))
    watch = int(surge.classify(p, threshold)[0])
    issued = time.time()
    if not origin <= issued < origin + step:
        return
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS watches(
           version TEXT,pair TEXT,h TEXT,origin INTEGER,issued REAL,
           down REAL,up REAL,threshold REAL,watch INTEGER,
           PRIMARY KEY(version,pair,h,origin))""")
        con.execute(
            "INSERT OR IGNORE INTO watches VALUES(?,?,?,?,?,?,?,?,?)",
            (
                surge.VERSION,
                pair,
                h,
                origin,
                issued,
                float(p[0, 0]),
                float(p[0, 2]),
                threshold,
                watch,
            ),
        )


def read(con: sqlite3.Connection, pair: str, now: int, ready: bool) -> dict[str, Any]:
    current = {}
    live = {}
    path = Path("results/surge.csv")
    rows = []
    if path.exists():
        with path.open(encoding="utf8") as src:
            rows = [
                r
                for r in csv.DictReader(src)
                if r["pair"] == pair and r["period"] in ("recent", "all")
            ]
    if ready:
        for h, step in pulse.STEPS.items():
            latest = con.execute(
                """SELECT * FROM watches WHERE version=? AND pair=? AND h=?
                AND origin=?""",
                (surge.VERSION, pair, h, now // step * step),
            ).fetchone()
            if latest:
                current[h] = dict(latest)
            counts = con.execute(
                """WITH results AS (
                SELECT w.watch AS w,round(c.outcome/c.price-1,12) AS r
                FROM watches w JOIN calls c ON w.pair=c.pair AND w.h=c.horizon
                AND w.origin=c.origin WHERE w.version=? AND w.pair=? AND w.h=?
                AND c.version=? AND c.outcome IS NOT NULL AND c.target<=?
                AND w.issued-w.origin BETWEEN 0 AND 10 AND w.origin>=?)
                SELECT count(*) AS n,count(*) FILTER(WHERE abs(r)>=0.005) AS events,
                count(*) FILTER(WHERE w!=1) AS alerts,
                count(*) FILTER(WHERE w!=1 AND abs(r)<0.005) AS false_alerts,
                count(*) FILTER(WHERE (w=2 AND r>=0.005) OR (w=0 AND r<=-0.005)) AS correct
                FROM results""",
                (surge.VERSION, pair, h, pulse.VERSION, now, now - 30 * 86400),
            ).fetchone()
            live[h] = dict(counts)
    direction = []
    path = Path("results/direction.csv")
    if path.exists():
        with path.open(encoding="utf8") as src:
            direction = [
                r
                for r in csv.DictReader(src)
                if r["pair"] == pair and r["period"] in ("recent", "all") and r["scope"] != "bars"
            ]
    return dict(current=current, live=live, rows=rows, direction=direction)
