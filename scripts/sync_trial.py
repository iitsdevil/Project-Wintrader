"""Prospective synchronized watch decisions. The attached shadow ledger is read-only."""

import math
import time

import numpy as np
import pandas as pd
from focus15_feed import OUT as CACHE
from focus15_live_models import aggregate
from shadow_models import Candidates
from studio_history import bounds

from wintrader import breakout, focus15
from wintrader.focus_review import cross_features, minute_features
from wintrader.surge import PAIRS

STEP = 900
DEADLINE = 10
SCHEMA = """
CREATE TABLE IF NOT EXISTS registration(
 id INTEGER PRIMARY KEY CHECK(id=1), version TEXT NOT NULL, registered REAL NOT NULL,
 start INTEGER NOT NULL, finish INTEGER NOT NULL, CHECK(registered<start AND start<finish));
CREATE TABLE IF NOT EXISTS warmup(
 origin INTEGER NOT NULL,pair TEXT NOT NULL,score REAL NOT NULL CHECK(score BETWEEN 0 AND 1),
 PRIMARY KEY(origin,pair));
CREATE TABLE IF NOT EXISTS initial(
 origin INTEGER NOT NULL CHECK(origin%900=0), pair TEXT NOT NULL,
 issued REAL NOT NULL CHECK(issued BETWEEN origin AND origin+10),
 price REAL NOT NULL CHECK(price>0), score REAL NOT NULL, level REAL NOT NULL,
 standard INTEGER NOT NULL, reference INTEGER NOT NULL, balance INTEGER NOT NULL CHECK(balance>=0),
 proposed INTEGER NOT NULL, alert INTEGER NOT NULL,
 CHECK(standard<=alert AND alert<=proposed), PRIMARY KEY(origin,pair));
CREATE TABLE IF NOT EXISTS recheck(
 origin INTEGER NOT NULL, pair TEXT NOT NULL,
 issued REAL NOT NULL CHECK(issued BETWEEN origin+60 AND origin+70),
 change REAL NOT NULL, threshold REAL NOT NULL, excursion REAL NOT NULL,
 joint INTEGER NOT NULL, eligible INTEGER NOT NULL, proposed INTEGER NOT NULL, alert INTEGER NOT NULL,
 CHECK(alert<=proposed AND proposed<=eligible AND proposed<=joint),
 PRIMARY KEY(origin,pair),FOREIGN KEY(origin,pair) REFERENCES initial(origin,pair));
"""


def warmup(before):
    """Seed rolling levels from closed post-lock candles. No trial labels or alerts."""
    minute = {p: pd.read_parquet(CACHE / f"{p}.parquet") for p in PAIRS}
    end = min(before, *(int(m.index[-1].timestamp()) for m in minute.values()))
    minute = {p: m.loc[: pd.Timestamp(end, unit="s", tz="UTC")] for p, m in minute.items()}
    bars = {p: aggregate(m, end) for p, m in minute.items()}
    market = pd.DataFrame({p: b.close for p, b in bars.items()})
    local = {p: minute_features(m, bars[p].index) for p, m in minute.items()}
    models = Candidates()
    rows = []
    for i, p in enumerate(PAIRS):
        b = bars[p]
        x = focus15.features(b, market, minute[p], p, i, bounds(b))
        z = x.join(cross_features(local, p)).dropna(subset=models.new.feature_name()).tail(5376)
        if len(z) < 120:
            raise ValueError("Insufficient warm-up")

        def predict(tree, fields, z=z):
            return tree.predict(z[fields], validate_features=True, num_threads=2)

        focus = (
            predict(models.old.trees["focus"], focus15.RISK)
            + predict(models.old.trees["boost"], breakout.RISK)
        ) * 0.5
        score = (focus + predict(models.new, models.new.feature_name())) * 0.5
        rows.extend((int(t.timestamp()), p, float(v)) for t, v in zip(z.index, score, strict=True))
    return rows


def register(db, version, source_version, clock=time.time, seed=warmup):
    db.execute("PRAGMA foreign_keys=ON")
    start_ref, end, source = db.execute("SELECT start,finish,version FROM shadow.trial").fetchone()
    if source != source_version:
        raise ValueError("Shadow fingerprint mismatch")
    db.executescript(SCHEMA)
    for table in ("registration", "warmup", "initial", "recheck"):
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_{action}
                BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'immutable'); END""")
    existing = db.execute("SELECT start,finish,version FROM registration").fetchone()
    if existing:
        if existing[2] != version or existing[1] != end:
            raise ValueError("Refusing to mix protocols")
        return existing[:2]
    data = seed(start_ref - STEP)
    if any(t >= start_ref for t, _, _ in data):
        raise ValueError("Warm-up overlaps recorded Range scores")
    with db:
        db.executemany("INSERT INTO warmup VALUES(?,?,?)", data)
        now = clock()
        start = max(start_ref, (int(now) // STEP + 1) * STEP)
        db.execute("INSERT INTO registration VALUES(1,?,?,?,?)", (version, now, start, end))
    return start, end


def levels(db, origin):
    history = {p: [] for p in PAIRS}
    for pair, score in db.execute(
        """SELECT pair,score FROM (
        SELECT pair,score,origin FROM warmup
        UNION ALL SELECT pair,probability,origin FROM shadow.issued WHERE model='range')
        WHERE origin<? ORDER BY origin""",
        (origin,),
    ):
        history[pair].append(score)
    if min(map(len, history.values())) < 120:
        raise ValueError("Too few prior Range scores")
    return {
        p: math.sqrt(np.quantile(v[-1344:], 0.8) * np.quantile(v[-5376:], 0.8))
        for p, v in history.items()
    }


def credits(db, origin):
    rows = db.execute(
        """WITH calls AS (
        SELECT a.origin,a.pair,a.reference,max(a.alert,coalesce(b.alert,0)) AS sent,o.event
        FROM initial a LEFT JOIN recheck b USING(origin,pair)
        LEFT JOIN shadow.outcomes o USING(origin,pair) WHERE a.origin<?)
        SELECT pair,sum(CASE WHEN origin<=?-1800 AND event IS NOT NULL
          THEN (reference-sent)*(1-event) WHEN sent>reference THEN -1 ELSE 0 END)
        FROM calls GROUP BY pair""",
        (origin, origin),
    )
    result = {p: 0 for p in PAIRS}
    result.update(dict(rows))
    if min(result.values()) < 0:
        raise ValueError("False-alarm allowance exceeded")
    return result


def commit_rows(db, table, rows, cutoff, clock):
    if len(rows) != len(PAIRS) or {r[1] for r in rows} != set(PAIRS):
        raise ValueError("Incomplete comparison")
    with db:
        db.executemany(f"INSERT INTO {table} VALUES(" + ",".join("?" * len(rows[0])) + ")", rows)
        if clock() > cutoff:
            db.rollback()
            return False
    return True


def initial(db, origin, clock=time.time):
    start, end = db.execute("SELECT start,finish FROM registration").fetchone()
    if not start <= origin < end or origin % STEP:
        raise ValueError("Outside trial")
    if db.execute("SELECT 1 FROM initial WHERE origin=?", (origin,)).fetchone():
        return False
    batch = db.execute(
        """SELECT a.pair,a.price,a.probability,a.alert,w.alert,a.issued
        FROM shadow.issued a JOIN shadow.issued w USING(origin,pair)
        WHERE a.origin=? AND a.model='range' AND w.model='range_watch'""",
        (origin,),
    ).fetchall()
    if len(batch) != len(PAIRS):
        return False
    thresholds = levels(db, origin)
    balance = credits(db, origin)
    issued = clock()
    if not origin <= issued <= origin + DEADLINE:
        return False
    rows = []
    for p, price, score, standard, base, when in batch:
        if not origin <= when <= issued:
            raise ValueError("Reference unavailable at issuance")
        proposed = int(standard or score > thresholds[p])
        on = int(proposed and (base or balance[p] > 0))
        rows.append(
            (
                origin,
                p,
                issued,
                price,
                score,
                float(thresholds[p]),
                standard,
                base,
                balance[p],
                proposed,
                on,
            )
        )
    return commit_rows(db, "initial", rows, origin + DEADLINE, clock)


def minute_signal(m, price, origin):
    index = pd.date_range(pd.Timestamp(origin - 3600, unit="s", tz="UTC"), periods=62, freq="min")
    if not m.index.equals(index) or not np.isfinite(m.to_numpy()).all() or m.close.iloc[-2] != price:
        raise ValueError("Unmatched closed minute")
    returns = m.close.pct_change(fill_method=None)
    level = float(np.float32(returns.iloc[1:-1].abs().quantile(0.9)))
    excursion = max(m.high.iloc[-1] / price - 1, 1 - m.low.iloc[-1] / price)
    return float(returns.iloc[-1]), level, float(excursion)


def recheck(db, origin, minutes, clock=time.time):
    if db.execute("SELECT 1 FROM recheck WHERE origin=?", (origin,)).fetchone():
        return False
    base = db.execute(
        """SELECT pair,price,reference,balance,alert FROM initial WHERE origin=?""", (origin,)
    ).fetchall()
    if len(base) != len(PAIRS):
        return False
    moves = {p: minute_signal(minutes[p], price, origin) for p, price, *_ in base}
    joint = int(all(v > t for v, t, _ in moves.values()) or all(v < -t for v, t, _ in moves.values()))
    issued = clock()
    if not origin + 60 <= issued <= origin + 60 + DEADLINE:
        return False
    rows = []
    for p, _, ref, credit, early in base:
        v, t, extent = moves[p]
        eligible = int(not early and np.round(extent, 12) < 0.005)
        proposed = int(eligible and joint)
        on = int(proposed and (ref or credit > 0))
        rows.append((origin, p, issued, v, t, extent, joint, eligible, proposed, on))
    return commit_rows(db, "recheck", rows, origin + 60 + DEADLINE, clock)
