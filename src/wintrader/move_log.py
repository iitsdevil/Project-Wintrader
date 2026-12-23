"""Append-only forecasts. Resolve against the existing exact-close ledger."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd

from wintrader import moves, pulse


def record(db: Path, pair: str, h: str, bars: pd.DataFrame, leader: pd.Series | None) -> None:
    origin = int(bars.index[-1])
    if pair != "BTCUSDT" and leader is None:
        raise ValueError("Missing BTC candles")
    predictions = moves.predict(bars, leader)
    if predictions.empty or predictions.index[-1] != origin:
        raise ValueError("Incomplete synchronized history")
    row = predictions.iloc[-1].to_dict()
    row["regime"] = moves.REGIMES[int(row["state"])]
    if leader is not None:
        row["btc_last"] = float(leader.reindex(bars.index).pct_change(fill_method=None).iloc[-1])
    issued = time.time()
    if not origin <= issued < origin + pulse.STEPS[h]:
        raise ValueError("Forecast expired")
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS moves(
            version TEXT,pair TEXT,horizon TEXT,origin INTEGER,issued REAL,forecast TEXT,
            PRIMARY KEY(version,pair,horizon,origin))""")
        con.execute(
            "INSERT OR IGNORE INTO moves VALUES(?,?,?,?,?,?)",
            (moves.VERSION, pair, h, origin, issued, json.dumps(row, allow_nan=False)),
        )


def report(con: sqlite3.Connection, pair: str, now: int) -> dict[str, Any]:
    current = {}
    history = []
    for h, step in pulse.STEPS.items():
        row = con.execute(
            """SELECT issued,forecast FROM moves WHERE version=? AND pair=?
            AND horizon=? AND origin=?""",
            (moves.VERSION, pair, h, now // step * step),
        ).fetchone()
        if row:
            current[h] = dict(json.loads(row[1]), origin=now // step * step, issued=row[0])
        for days in (1, 7, 30, 90):
            # Limit to the originally issued model and timely forecasts only.
            n, right, inside, loss = con.execute(
                """WITH scored AS (
              SELECT json_extract(m.forecast,'$.up') AS u,
                json_extract(m.forecast,'$.down') AS d,
                json_extract(m.forecast,'$.inside') AS s,
                round(c.outcome/c.price-1,12) AS r
              FROM moves m JOIN calls c USING(pair,horizon,origin)
              WHERE m.version=? AND c.version=? AND m.pair=? AND m.horizon=?
                AND m.origin>=? AND c.target<=? AND c.outcome IS NOT NULL
                AND m.issued-m.origin BETWEEN 0 AND 10)
              SELECT count(*),sum((CASE WHEN d>=s AND d>=u THEN -1 WHEN s>=u THEN 0 ELSE 1 END)
                =((r>=0.005)-(r<=-0.005))), sum(abs(r)<0.005),
                avg(u*u+d*d+s*s+1-2*(CASE WHEN r>=0.005 THEN u WHEN r<=-0.005 THEN d ELSE s END))
                FROM scored""",
                (moves.VERSION, pulse.VERSION, pair, h, now - days * 86400, now),
            ).fetchone()
            history.append(dict(h=h, days=days, n=n, right=right, inside=inside, brier=loss))
    return dict(current=current, history=history)
