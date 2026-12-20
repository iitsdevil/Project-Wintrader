"""Append-only seven-way desktop study. Both upstream ledgers are read-only."""

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from checkpoint_models import panels

from wintrader.surge import PAIRS

MODELS = ("adaptive", "adaptive_shared", "adaptive_fast")
REFS = ("focus", "range", "pressure", "sync")
TIMES = (0, 15, 30, 60, 120, 180)
STEP = 900
LIMIT = 10
SCHEMA = """
CREATE TABLE IF NOT EXISTS protocol(id INTEGER PRIMARY KEY CHECK(id=1),
    registered REAL NOT NULL,start INTEGER NOT NULL,finish INTEGER NOT NULL,version TEXT NOT NULL,
    CHECK(registered<start AND start<finish));
CREATE TABLE IF NOT EXISTS calls(
    origin INTEGER NOT NULL CHECK(origin%900=0), pair TEXT NOT NULL, model TEXT NOT NULL,
    delay INTEGER NOT NULL CHECK(delay IN (0,15,30,60,120,180)),
    issued REAL NOT NULL CHECK(issued BETWEEN origin+delay AND origin+delay+10),
    refs INTEGER NOT NULL CHECK(refs BETWEEN 0 AND 15),
    price REAL NOT NULL, anchor REAL NOT NULL, standard INTEGER NOT NULL,
    focus_credit INTEGER NOT NULL,range_credit INTEGER NOT NULL,
    pressure_credit INTEGER NOT NULL,sync_credit INTEGER NOT NULL,
    score REAL NOT NULL,threshold REAL NOT NULL,change REAL NOT NULL,excursion REAL NOT NULL,
    joint INTEGER NOT NULL, eligible INTEGER NOT NULL,
    proposed INTEGER NOT NULL,alert INTEGER NOT NULL,
    PRIMARY KEY(origin,delay,pair,model), CHECK(alert<=proposed AND proposed<=eligible),
    CHECK(delay NOT IN (15,30) OR model='adaptive_fast'));
CREATE UNIQUE INDEX IF NOT EXISTS first_alert ON calls(origin,pair,model) WHERE alert=1;
CREATE INDEX IF NOT EXISTS initial_calls ON calls(origin,pair,model) WHERE delay=0;
"""


def register(db, version, sync_version, shadow_version, clock=time.time):
    begin, end, source = db.execute("SELECT start,finish,version FROM synced.registration").fetchone()
    other, key = db.execute("SELECT finish,version FROM shadow.trial").fetchone()
    if end != other or source != sync_version or key != shadow_version:
        raise ValueError("Reference protocol mismatch")
    db.executescript(SCHEMA)
    for table in ("protocol", "calls"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_{op} BEFORE {op} ON {table}
                        BEGIN SELECT RAISE(ABORT,'immutable'); END""")
    prior = db.execute("SELECT start,finish,version FROM protocol").fetchone()
    if prior:
        if prior[1:] != (end, version):
            raise ValueError("Refusing to mix model versions")
        return prior[:2]
    now = clock()
    start = max(begin, (int(now) // STEP + 1) * STEP)
    with db:
        db.execute("INSERT INTO protocol VALUES (1,?,?,?,?)", (now, start, end, version))
    return start, end


def credits(db, t):
    # A call issued before Sync rechecks must reserve independently of that later warning.
    sums = ", ".join(
        f"""SUM(CASE WHEN i.origin<=?1-1800 AND o.received<=?1
        THEN (((i.refs | (8*coalesce(r.alert,0))) & {bit})!=0
              )*(1-o.event) - coalesce(a.alert,0)*(1-o.event)
        WHEN a.alert=1 AND (a.refs & {bit})=0 THEN -1 ELSE 0 END)"""
        for bit in (1, 2, 4, 8)
    )
    rows = db.execute(
        f"""SELECT i.pair,i.model,{sums} FROM calls i
        LEFT JOIN calls a ON a.origin=i.origin AND a.pair=i.pair AND a.model=i.model AND a.alert=1
        LEFT JOIN synced.recheck r ON r.origin=i.origin AND r.pair=i.pair
        LEFT JOIN shadow.outcomes o ON o.origin=i.origin AND o.pair=i.pair
        WHERE i.delay=0 AND i.origin<?1 GROUP BY i.pair,i.model""",
        (t,),
    )
    result = {(p, m): (0, 0, 0, 0) for p in PAIRS for m in MODELS}
    for p, m, *balance in rows:
        if min(balance) < 0:
            raise ValueError("False-alarm limit exceeded")
        result[p, m] = tuple(balance)
    return result


@dataclass(frozen=True)
class Signal:
    score: float
    change: float = 0.0
    excursion: float = 0.0
    joint: bool = False


def decide(name, delay, refs, anchor, standard, balances, signal, previous):
    level = anchor * (1.1 - 0.35 * min(1, min(balances) / 24))
    eligible = not previous and round(signal.excursion, 12) < 0.005
    if delay in (15, 30, 60):
        level = 0.0015 if delay == 60 else 0.001
        qualified = signal.joint and abs(signal.change) >= level
    else:
        qualified = signal.score > level or (
            delay == 0 and (standard or (name == "adaptive_shared" and refs == 15))
        )
    proposed = eligible and qualified
    accepted = proposed and all(refs & (1 << i) or credit > 0 for i, credit in enumerate(balances))
    return level, int(eligible), int(proposed), int(accepted)


def initial(db, t, levels):
    source = db.execute(
        """SELECT s.pair,s.price,s.standard,s.score,s.level,
      f.alert+2*g.alert+4*h.alert+8*s.alert, max(s.issued,f.issued,g.issued,h.issued)
      FROM synced.initial s JOIN shadow.issued f USING(origin,pair)
      JOIN shadow.issued g USING(origin,pair) JOIN shadow.issued h USING(origin,pair)
      WHERE s.origin=? AND f.model='focus_watch' AND g.model='range_watch'
      AND h.model='pressure_watch' AND f.price=s.price AND g.price=s.price AND h.price=s.price""",
        (t,),
    ).fetchall()
    if {x[0] for x in source} != set(PAIRS):
        return [], {}
    balance = credits(db, t)
    base = []
    signals = {}
    for p, price, standard, score, level, mask, stamp in source:
        signals[p] = Signal(score)
        for name in MODELS:
            base.append(
                (
                    p,
                    name,
                    price,
                    math.sqrt(level * levels[p]),
                    standard,
                    mask,
                    stamp,
                    *balance[p, name],
                )
            )
    return base, signals


def prices(db, t):
    return dict(db.execute("SELECT DISTINCT pair,price FROM calls WHERE origin=? AND delay=0", (t,)))


def record(db, t, delay, levels, signals=None, clock=time.time):
    start, end = db.execute("SELECT start,finish FROM protocol").fetchone()
    if t % STEP or not start <= t < end or delay not in TIMES:
        raise ValueError("Invalid slot")
    if db.execute("SELECT 1 FROM calls WHERE origin=? AND delay>=?", (t, delay)).fetchone():
        return False
    if not delay:
        base, signals = initial(db, t, levels)
    else:
        base = db.execute(
            """SELECT i.pair,i.model,i.price,i.anchor,i.standard,
          i.refs | (8*coalesce(r.alert,0)),coalesce(r.issued,i.issued),
          i.focus_credit,i.range_credit,i.pressure_credit,i.sync_credit
          FROM calls i LEFT JOIN synced.recheck r ON r.origin=i.origin AND r.pair=i.pair AND ?>=60
          WHERE i.origin=? AND i.delay=0""",
            (delay, t),
        ).fetchall()
        if delay == 60:
            signals = {
                p: Signal(abs(move), move, extent, bool(joint))
                for p, move, extent, joint in db.execute(
                    "SELECT pair,change,excursion,joint FROM synced.recheck WHERE origin=?", (t,)
                )
            }
    if len(base) != 9 or not signals or set(signals) != set(PAIRS):
        return False
    previous = set(db.execute("SELECT pair,model FROM calls WHERE origin=? AND alert=1", (t,)))
    now = clock()
    if not t + delay <= now <= t + delay + LIMIT:
        return False
    rows = []
    for p, name, price, anchor, standard, mask, stamp, *balance in base:
        if delay in (15, 30) and name != "adaptive_fast":
            continue
        s = signals[p]
        if not (
            t <= stamp <= now
            and 0 <= s.score <= 1
            and 0 <= s.excursion
            and all(map(math.isfinite, (s.score, s.change, s.excursion, anchor)))
        ):
            raise ValueError("Unconfirmed inputs")
        level, ok, proposal, alert = decide(
            name, delay, mask, anchor, standard, balance, s, (p, name) in previous
        )
        rows.append(
            (
                t,
                p,
                name,
                delay,
                now,
                mask,
                price,
                anchor,
                standard,
                *balance,
                float(s.score),
                float(level),
                float(s.change),
                float(s.excursion),
                int(s.joint),
                ok,
                proposal,
                alert,
            )
        )
    with db:
        db.executemany("INSERT INTO calls VALUES(" + ",".join("?" * 21) + ")", rows)
        if clock() > t + delay + LIMIT:
            db.rollback()
            return False
    return True


def observe(t, delay, price, minutes, seconds, trees):
    """Use exactly 61 origin minutes and only closed candles through the checkpoint."""
    index = pd.DatetimeIndex([pd.Timestamp(t, unit="s", tz="UTC")])
    moves = {}
    sides = []
    out = {}
    early = delay in (15, 30)
    if not early and delay not in (120, 180):
        raise ValueError("Unexpected feed delay")
    for p in PAIRS:
        m = minutes[p]
        ix = pd.date_range(
            index[0] - pd.Timedelta(hours=1), periods=61 + (0 if early else delay // 60), freq="min"
        )
        if not m.index.equals(ix) or m.close.iloc[60] != price[p] or not np.isfinite(m.values).all():
            raise ValueError("Minute mismatch")
        z = seconds[p] if early else m.iloc[61:]
        if early:
            expected = pd.date_range(index[0] + pd.Timedelta(seconds=1), periods=delay, freq="s")
            if not z.index.equals(expected):
                raise ValueError("Seconds mismatch")
        move = z.close.iloc[-1] / price[p] - 1
        excursion = max(z.high.max() / price[p] - 1, 1 - z.low.min() / price[p])
        moves[p] = move, excursion
        if early:
            tail = float(np.float32(m.close.pct_change(fill_method=None).abs().quantile(0.9)))
            threshold = tail * math.sqrt(delay / 60)
            sides.append(1 if move > threshold else -1 if move < -threshold else 0)
    if early:
        joint = abs(sum(sides)) == 3
        return {p: Signal(abs(v), v, x, joint) for p, (v, x) in moves.items()}
    model = trees[delay]
    features = panels(minutes, index, delay // 60)
    fields = model.feature_name()
    for p in PAIRS:
        score = model.predict(features[p][fields], num_threads=1, validate_features=True)[0]
        out[p] = Signal(float(score), *moves[p])
    return out
