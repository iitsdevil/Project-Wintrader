"""Isolated, append-only 15m forward comparison. No live database dependencies."""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable

from wintrader.surge import PAIRS

STEP = 900
TIMELY = 10
DAYS = 56
SCHEMA = """
CREATE TABLE IF NOT EXISTS trial(
 id INTEGER PRIMARY KEY CHECK(id=1), registered REAL NOT NULL, start INTEGER NOT NULL,
 finish INTEGER NOT NULL, version TEXT NOT NULL, CHECK(registered<start AND start<finish));
CREATE TABLE IF NOT EXISTS issued(
 origin INTEGER NOT NULL CHECK(origin%900=0), pair TEXT NOT NULL, model TEXT NOT NULL,
 price REAL NOT NULL CHECK(price>0), issued REAL NOT NULL CHECK(issued>=origin AND issued<=origin+10),
 probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
 alert INTEGER NOT NULL CHECK(alert IN(0,1)),
 threshold REAL NOT NULL CHECK(threshold BETWEEN 0 AND 1),
 PRIMARY KEY(origin,pair,model));
CREATE TABLE IF NOT EXISTS outcomes(
 origin INTEGER NOT NULL, pair TEXT NOT NULL, received REAL NOT NULL CHECK(received>=origin+900),
 price REAL NOT NULL CHECK(price>0), event INTEGER NOT NULL CHECK(event IN(0,1)),
 PRIMARY KEY(origin,pair));
"""


def register(db: sqlite3.Connection, version: str, now: float) -> tuple[int, int]:
    db.executescript(SCHEMA)
    for table in ("trial", "issued", "outcomes"):
        for verb in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_{verb} BEFORE {verb} ON {table}
                BEGIN SELECT RAISE(ABORT,'immutable'); END""")
    start = (int(now) // STEP + 1) * STEP
    with db:
        db.execute(
            "INSERT OR IGNORE INTO trial VALUES(1,?,?,?,?)",
            (now, start, start + DAYS * 86400, version),
        )
    start, finish, recorded = db.execute("SELECT start,finish,version FROM trial").fetchone()
    if recorded != version:
        raise ValueError("Frozen forward model or protocol changed. Refusing to mix results.")
    return start, finish


def record(
    db: sqlite3.Connection,
    origin: int,
    predictions: dict,
    names: dict,
    clock: Callable[[], float] = time.time,
) -> bool:
    start, finish = db.execute("SELECT start,finish FROM trial").fetchone()
    if not start <= origin < finish or origin % STEP:
        raise ValueError("Outside trial")
    if set(predictions) != set(PAIRS):
        raise ValueError("Incomplete coin set")
    if db.execute("SELECT 1 FROM issued WHERE origin=?", (origin,)).fetchone():
        return False
    rows = []
    issued = clock()
    if not origin <= issued <= origin + TIMELY:
        return False
    for pair, (price, values) in predictions.items():
        if set(values) != set(names) or not math.isfinite(price) or price <= 0:
            raise ValueError("Unmatched observations")
        for name, (prob, alert, level) in values.items():
            rows.append((origin, pair, name, price, issued, prob, alert, level))
    with db:
        db.executemany("INSERT INTO issued VALUES(?,?,?,?,?,?,?,?)", rows)
        if clock() > origin + TIMELY:
            db.rollback()
            return False
    return True


def settle(
    db: sqlite3.Connection,
    through: int,
    close: Callable[[str, int], float],
    clock: Callable[[], float] = time.time,
) -> int:
    """May recover a late outcome at its exact close, never invent a missing prediction."""
    now = clock()
    if through > now:
        raise ValueError("Future candle")
    pending = db.execute(
        """SELECT DISTINCT i.origin,i.pair,i.price FROM issued i
        LEFT JOIN outcomes o USING(origin,pair) WHERE o.origin IS NULL AND i.origin+900<=?""",
        (through,),
    ).fetchall()
    rows = []
    for origin, pair, price in pending:
        actual = close(pair, origin + STEP)
        if not math.isfinite(actual) or actual <= 0:
            raise ValueError("Bad close")
        event = int(abs(round(actual / price - 1, 12)) >= 0.005)
        rows.append((origin, pair, clock(), actual, event))
    with db:
        db.executemany("INSERT INTO outcomes VALUES(?,?,?,?,?)", rows)
    return len(rows)


def summary(db: sqlite3.Connection) -> list[dict]:
    query = """WITH scores AS (
      SELECT i.pair,i.model,i.alert,i.probability,o.event FROM issued AS i
      INNER JOIN outcomes AS o USING(origin,pair))
    SELECT pair,model,count(*),sum(event),sum(alert),sum(event*alert),
      avg((event-probability)*(event-probability))
    FROM (SELECT * FROM scores UNION ALL
          SELECT 'all',model,alert,probability,event FROM scores)
    GROUP BY pair,model ORDER BY pair,model"""
    rows = []
    for pair, model, n, events, alerts, hits, brier in db.execute(query):
        false = alerts - hits
        miss = events - hits
        rows.append(
            dict(
                pair=pair,
                model=model,
                n=n,
                events=events,
                alerts=alerts,
                hits=hits,
                false_alerts=false,
                missed=miss,
                accuracy=(n - miss - false) / n,
                precision=hits / alerts if alerts else None,
                recall=hits / events if events else None,
                false_rate=false / (n - events) if n > events else None,
                brier=brier,
            )
        )
    return rows
