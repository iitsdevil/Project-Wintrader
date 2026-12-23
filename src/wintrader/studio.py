"""Read-only scorecards and immutable, prospective research. Never trades."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import pulse, range_trial

VERSION = "studio-1"
START = 1794700800  # 2026-11-15 UTC, after the locked interval
SCHEMA = """CREATE TABLE IF NOT EXISTS experiments(
 version TEXT,pair TEXT,horizon TEXT,origin INTEGER,issued REAL,body TEXT,
 PRIMARY KEY(version,pair,horizon,origin))"""
BARS = """CREATE TABLE IF NOT EXISTS observed(
 pair TEXT,horizon TEXT,t INTEGER,low REAL,high REAL,volume REAL,close REAL,
 PRIMARY KEY(pair,horizon,t))"""
Row = dict[str, Any]


def rate(x: list[Any]) -> float | None:
    return sum(x) / len(x) if x else None


def score(rows: list[Row]) -> Row:
    """Only settled, timely calls. Baselines use information available at issue."""
    n = len(rows)
    if not n:
        return {"n": 0}
    hit, flat, up, loss, rev, base, base_loss = [], [], [], [], [], [], []
    bins: list[list[float]] = [[0, 0, 0] for _ in range(10)]
    seen: dict[int, int] = {}
    pending = wins = 0
    for i, r in enumerate(rows):
        while pending < i and rows[pending]["resolved"] <= r["issued"]:
            prev = rows[pending]
            seen[prev["target"]] = int(prev["outcome"] > prev["price"])
            wins += seen[prev["target"]]
            pending += 1
        p, y = r["p"], int(r["outcome"] > r["price"])
        ref = (wins + 1) / (pending + 2)
        base.append((ref > 0.5) == y)
        base_loss.append((ref - y) ** 2)
        if r["origin"] in seen:
            rev.append((y != seen[r["origin"]], (p > 0.5) == y))
        up.append(y)
        flat.append(r["outcome"] == r["price"])
        hit.append((p > 0.5) == y)
        loss.append((p - y) ** 2)
        b = bins[min(9, int(p * 10))]
        b[0] += 1
        b[1] += p
        b[2] += y
    # Resample whole UTC days, retaining within-day serial dependence.
    days: dict[int, list[float]] = {}
    for r, ok, ref_ok in zip(rows, hit, base, strict=True):
        days.setdefault(r["origin"] // 86400, []).append(int(ok) - int(ref_ok))
    ci = None
    if len(days) >= 14:
        blocks = np.array([[sum(d), len(d)] for d in days.values()])
        draw = np.random.default_rng(7).integers(len(days), size=(1000, len(days)))
        totals = blocks[draw].sum(axis=1)
        ci = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()
    return dict(
        n=n,
        accuracy=rate(hit),
        nonup=1 - sum(up) / n,
        flat=rate(flat),
        changed=rate([a for a, f in zip(hit, flat, strict=True) if not f]),
        up_calls=sum(r["p"] > 0.5 for r in rows),
        brier=rate(loss),
        base=rate(base),
        base_loss=rate(base_loss),
        ci=ci,
        reversal=rate([x[0] for x in rev]),
        paired=rate([x[1] for x in rev]),
        pairs=len(rev),
        ece=sum(abs(p - y) for _, p, y in bins) / n,
        reliability=[[k, p / k, y / k] for k, p, y in bins if k],
    )


def adapt(lo: float, hi: float, errors: list[tuple[float, float]]) -> tuple[float, float]:
    """Correct each endpoint in units of original width, using settled errors only."""
    if len(errors) < 60:
        return lo, hi
    w = hi - lo
    return (
        lo + w * float(np.clip(np.quantile([x for x, _ in errors], 0.1), -0.2, 0.2)),
        hi + w * float(np.clip(np.quantile([y for _, y in errors], 0.9), -0.2, 0.2)),
    )


def record(db: Path, pair: str, h: str, bars: pd.DataFrame) -> None:
    t = int(bars.index[-1])
    step = pulse.STEPS[h]
    if t < START or len(bars) < 722 or not np.all(np.diff(bars.index[-722:]) == step):
        return
    bars = bars.tail(722)
    with sqlite3.connect(db) as con:
        con.execute(BARS)
        con.execute(SCHEMA)
        key = VERSION, pair, h, t
        if con.execute(
            "SELECT 1 FROM experiments WHERE version=? AND pair=? AND horizon=? AND origin=?", key
        ).fetchone():
            return
        old = (
            con.execute(
                """SELECT c.outcome,r.low,r.high FROM calls c
          JOIN ranges r USING(pair,horizon,origin)
          WHERE c.version=? AND r.version=? AND c.pair=? AND c.horizon=?
          AND c.origin>=? AND c.target<=? AND c.resolved<=? AND r.high>r.low
          AND r.issued-origin BETWEEN 0 AND 10 AND c.issued-origin BETWEEN 0 AND 10
          ORDER BY origin DESC LIMIT 240""",
                (pulse.VERSION, range_trial.VERSION, pair, h, START, t, time.time()),
            ).fetchall()
            if h in range_trial.FRAMES
            else []
        )
        errors = [((y - low) / (u - low), (y - u) / (u - low)) for y, low, u in old]
        prices = bars.close
        price = float(prices.iloc[-1])
        ret = prices.pct_change(fill_method=None).iloc[1:]
        scale = max(float(ret.abs().tail(48).mean()), pulse.COST)
        lo, hi = range_trial.adaptive_range(prices)
        bounds = adapt(lo, hi, errors)
        dist = ret.to_numpy()
        probs = (
            np.histogram(dist, [-np.inf, -2 * scale, -scale, scale, 2 * scale, np.inf])[0] / len(dist)
        ).tolist()
        mean = float(bars.volume.iloc[-49:-1].mean())
        ratio = float(bars.volume.iloc[-1]) / mean if mean else None
        short = float(ret.abs().tail(8).mean())
        long = float(ret.abs().tail(192).mean())
        drift = float(ret.tail(24).sum())
        state = (
            "Thin"
            if ratio is not None and ratio < 0.25
            else "Volatile"
            if short > 1.6 * long
            else "Rising"
            if drift > 6 * long
            else "Falling"
            if drift < -6 * long
            else "Range"
        )
        body = dict(
            v2=bounds,
            samples=len(errors),
            vol=short,
            volume=ratio,
            regime=state,
            scale=scale,
            probs=probs,
            trend=drift,
            down_touch=float(
                (bars.low.iloc[1:].to_numpy() / prices.iloc[:-1].to_numpy() <= lo / price).mean()
            ),
            up_touch=float(
                (bars.high.iloc[1:].to_numpy() / prices.iloc[:-1].to_numpy() >= hi / price).mean()
            ),
        )
        issued = time.time()
        if t <= issued < t + step:
            con.execute(
                "INSERT OR IGNORE INTO experiments VALUES(?,?,?,?,?,?)",
                (*key, issued, json.dumps(body, allow_nan=False)),
            )
        last = con.execute(
            "SELECT max(t) FROM observed WHERE pair=? AND horizon=?", (pair, h)
        ).fetchone()[0]
        con.executemany(
            "INSERT OR IGNORE INTO observed VALUES(?,?,?,?,?,?,?)",
            (
                (pair, h, int(i), float(low), float(u), float(v), float(c))
                for i, low, u, v, c in bars[["low", "high", "volume", "close"]].itertuples(name=None)
                if i >= START and (last is None or i > last)
            ),
        )


def interval(rows: list[Row]) -> Row:
    covered, touched, scores, errors, lower, upper = [], [], [], [], [], []
    for r in rows:
        low, u, y = r["lo"], r["hi"], r["outcome"]
        covered.append(low <= y <= u)
        lower.append(y < low)
        upper.append(y > u)
        if r.get("min") is not None:
            touched.append(r["min"] <= low)
        errors.append(abs((low + u) / 2 - y) / r["price"])
        scores.append((u - low + 10 * max(low - y, y - u, 0)) / r["price"])
    return dict(
        n=len(rows),
        inside=rate(covered),
        below=rate(lower),
        above=rate(upper),
        touch=rate(touched),
        paths=len(touched),
        loss=rate(scores),
        mae=rate(errors),
    )


def research(rows: list[Row]) -> Row:
    a, b, loss, touch = [], [], [], []
    states: dict[str, list[bool]] = {}
    actual, predicted = [], []
    for r in rows:
        x = r.get("exp")
        if not x or not 0 <= r["delay"] <= 10:
            continue
        states.setdefault(x["regime"], []).append((r["p"] > 0.5) == (r["outcome"] > r["price"]))
        change = r["outcome"] / r["price"] - 1
        k = int(np.searchsorted([-2, -1, 1, 2], change / x["scale"], side="right"))
        loss.append(sum((p - int(i == k)) ** 2 for i, p in enumerate(x["probs"])))
        actual.append((k > 2) - (k < 2))
        ps = x["probs"]
        predicted.append(int(np.argmax([sum(ps[:2]), ps[2], sum(ps[3:])])) - 1)
        if r.get("lo") is None:
            continue
        if r.get("min") is not None:
            touch.append((x["down_touch"] - (r["min"] <= r["lo"])) ** 2)
        if x["samples"] >= 60:
            a.append(r)
            b.append(dict(r, lo=x["v2"][0], hi=x["v2"][1]))
    tails = {}
    for name, v in (("up", 1), ("down", -1)):
        tp = sum(i == j == v for i, j in zip(actual, predicted, strict=True))
        tails[name] = dict(
            precision=tp / predicted.count(v) if predicted.count(v) else None,
            recall=tp / actual.count(v) if actual.count(v) else None,
        )
    return dict(
        v1=interval(a),
        v2=interval(b),
        movement=rate(loss),
        n=len(loss),
        touch_loss=rate(touch),
        tails=tails,
        states={k: [len(v), rate(v)] for k, v in states.items()},
    )


def card(con: sqlite3.Connection, tables: set[str], pair: str, h: str, now: int, days: int) -> Row:
    step = pulse.STEPS[h]
    end = now // step * step
    start = max(START, end - days * 86400)
    cols = ""
    joins = ""
    if "ranges" in tables:
        cols += ",r.low lo,r.high hi"
        joins += """
          LEFT JOIN ranges r ON r.pair=c.pair AND r.horizon=c.horizon
          AND r.origin=c.origin AND r.version=:rv AND r.issued-r.origin BETWEEN 0 AND 10"""
    if "experiments" in tables:
        cols += ",x.body,x.issued-c.origin delay"
        joins += """ LEFT JOIN experiments x ON x.pair=c.pair AND x.horizon=c.horizon
          AND x.origin=c.origin AND x.version=:xv AND x.issued<=:now"""
    if "observed" in tables:
        cols += ",o.low AS min,o.high AS max"
        joins += """ LEFT JOIN observed o ON o.pair=c.pair AND o.horizon=c.horizon
          AND o.t=c.target AND o.close=c.outcome"""
    data = [
        dict(r)
        for r in con.execute(
            f"""SELECT c.*{cols} FROM calls c {joins}
      WHERE c.version=:pv AND c.pair=:pair AND c.horizon=:h AND c.origin BETWEEN :start AND :end
      AND c.issued<=:now ORDER BY c.origin""",
            dict(
                rv=range_trial.VERSION,
                xv=VERSION,
                pv=pulse.VERSION,
                pair=pair,
                h=h,
                start=start,
                end=end,
                now=now,
            ),
        )
    ]
    for r in data:
        if r.get("body"):
            r["exp"] = json.loads(r.pop("body"))
    timely = [r for r in data if 0 <= r["issued"] - r["origin"] <= 10 and r["target"] <= now]
    rows = [r for r in timely if r["outcome"] is not None and r["resolved"] <= now]
    ranges = [r for r in rows if r.get("lo") is not None]
    current = data[-1] if data and data[-1]["origin"] == end else None
    book = None
    if "depth" in tables:
        book = con.execute(
            """SELECT spread_bp,imbalance,seen FROM depth WHERE pair=?
          AND seen BETWEEN ? AND ? ORDER BY seen DESC LIMIT 1""",
            (pair, now - 90, now),
        ).fetchone()
    from wintrader.futures_monitor import snapshot

    futures = snapshot(con, tables, pair, now)
    oi_change = None
    if "oi" in futures:
        previous = con.execute(
            """SELECT value FROM futures_ticks WHERE pair=? AND kind='oi'
            AND stamp BETWEEN ? AND ? ORDER BY stamp DESC LIMIT 1""",
            (pair, (now - 3750) * 1000, (now - 3600) * 1000),
        ).fetchone()
        if previous and previous[0] > 0:
            oi_change = futures["oi"]["value"] / previous[0] - 1
    walls = []
    if "walls" in tables:
        walls = [
            list(r)
            for r in con.execute(
                """SELECT seen,bid,bs,ask,asize FROM walls WHERE pair=? AND seen BETWEEN ? AND ?
               ORDER BY seen""",
                (pair, now - 1800, now),
            )
        ]
    frames = []
    if "ranges" in tables:
        frames = [
            dict(r)
            for r in con.execute(
                """SELECT r.horizon,r.low,r.high,c.target FROM ranges r JOIN calls c
            USING(pair,horizon,origin) WHERE r.version=? AND c.version=? AND pair=?
            AND origin<=? AND c.target>? AND r.issued<=? AND c.issued<=? ORDER BY c.target""",
                (range_trial.VERSION, pulse.VERSION, pair, now, now, now, now),
            )
        ]
    return dict(
        pair=pair,
        frames=frames,
        walls=walls,
        current=current,
        last=data[-1]["issued"] if data else None,
        start=start,
        expected=(end - start) // step,
        timely=len(timely),
        score=score(rows),
        band=interval(ranges),
        shadow=research(rows),
        history=[
            {
                k: r.get(k)
                for k in ("origin", "target", "price", "outcome", "p", "lo", "hi", "min", "max")
            }
            for r in rows[-720:]
        ],
        depth=dict(book) if book else None,
        futures=futures,
        oi_change=oi_change,
    )


def report(db: Path, pairs: list[str], h: str, now: int, days: int = 7) -> Row:
    out: Row = dict(
        at=now,
        horizon=h,
        days=days,
        version=VERSION,
        pulse=pulse.VERSION,
        range=range_trial.VERSION,
        cards=[],
    )
    if not db.is_file():
        return out
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        con.execute("BEGIN")
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "calls" in tables:
            out["cards"] = [card(con, tables, p, h, now, days) for p in pairs]
    return out
