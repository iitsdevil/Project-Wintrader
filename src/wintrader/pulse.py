"""One-step, closed-candle reference model. Same calculation in replay and HTTP."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import market_state, projection

STEPS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
WINDOW = 720
VERSION = "transition-1"
COST = 0.002


def estimate(close: pd.Series) -> pd.DataFrame:
    """Indexed by close time. Condition on the sign of the last return.
    Shrink towards even odds with 100 pseudo-observations. Ties count as non-up.
    """
    r = close.pct_change(fill_method=None)
    up = r.gt(0).astype(float).where(r.notna())
    prior = up.shift()
    n = prior.rolling(WINDOW).sum()
    hits = (prior * up).rolling(WINDOW).sum()
    count = n.where(up == 1, WINDOW - n)
    wins = hits.where(up == 1, up.rolling(WINDOW).sum() - hits)
    hist = r.rolling(WINDOW)
    return pd.DataFrame(
        dict(
            price=close,
            last=r,
            matches=count,
            p=(wins + 50) / (count + 100),
            low=hist.quantile(0.1),
            mid=hist.median(),
            high=hist.quantile(0.9),
            sigma=hist.std(),
        )
    ).dropna()


def snapshot(
    rows: list[dict[str, float]], pair: str, horizon: str, db: Path, now: int | None = None
) -> dict[str, Any]:
    step = STEPS[horizon]
    now = int(time.time()) if now is None else now
    frame = pd.DataFrame(rows)
    frame = frame.loc[frame.time + step <= now].tail(WINDOW + 2)
    if len(frame) != WINDOW + 2 or not frame.time.diff().iloc[1:].eq(step).all():
        raise ValueError("Incomplete or discontinuous history")
    end = int(frame.time.iloc[-1]) + step
    if end % step or now >= end + step:
        raise ValueError("Closed candle overdue or misaligned")
    prices = frame.set_index("time").close
    prices.index += step
    if not np.isfinite(prices).all() or prices.min() <= 0:
        raise ValueError("Invalid price")
    row = estimate(prices).iloc[-1]
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS calls(
            version TEXT, pair TEXT, horizon TEXT, origin INTEGER, issued INTEGER,
            target INTEGER, price REAL, p REAL, low REAL, mid REAL, high REAL,
            outcome REAL, resolved INTEGER, PRIMARY KEY(version,pair,horizon,origin))""")
        key = VERSION, pair, horizon
        pending = con.execute(
            """SELECT target FROM calls WHERE version=? AND pair=?
            AND horizon=? AND outcome IS NULL AND target<=?""",
            (*key, end),
        ).fetchall()
        for (target,) in pending:
            if target in prices.index:
                con.execute(
                    """UPDATE calls SET outcome=?, resolved=? WHERE version=? AND
                    pair=? AND horizon=? AND target=? AND outcome IS NULL""",
                    (float(prices[target]), now, *key, target),
                )
        con.execute(
            "INSERT OR IGNORE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
            (*key, end, now, end + step, row.price, row.p, row.low, row.mid, row.high),
        )
        issued, price, p, low, mid, high = con.execute(
            """SELECT issued,price,p,low,mid,high FROM calls WHERE version=? AND pair=?
            AND horizon=? AND origin=?""",
            (*key, end),
        ).fetchone()
        if (price, p, low, mid, high) != (row.price, row.p, row.low, row.mid, row.high):
            raise ValueError("Source revised since issue")
        total, right, flat, up = con.execute(
            """SELECT count(*),sum((p>0.5)=(outcome>price)),
                      count(CASE WHEN outcome=price THEN 1 END),
                      count(CASE WHEN outcome>price THEN 1 END)
            FROM calls WHERE version=? AND pair=? AND horizon=? AND outcome IS NOT NULL
            AND issued-origin BETWEEN 0 AND 10""",
            key,
        ).fetchone()
    preview = None
    if {"high", "low", "volume"} <= set(frame.columns):
        data = frame[["high", "low", "volume"]]
        if np.isfinite(data.to_numpy()).all() and (frame.volume >= 0).all():
            preview = projection.predict(frame)
    return dict(
        projection=preview,
        regime=market_state.current(prices),
        horizon=horizon,
        origin=end,
        target=end + step,
        issued=issued,
        price=price,
        p=p,
        low=price * (1 + low),
        mid=price * (1 + mid),
        high=price * (1 + high),
        last=row["last"],
        matches=int(row.matches),
        sigma=row.sigma,
        n=total,
        right=right,
        flat=flat,
        up=up,
        cost=COST,
        version=VERSION,
        decision="Wait",
        source="Binance spot",
    )
