"""Observed market data and paired historical comparisons for the dashboard."""

from __future__ import annotations

import csv
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd

from wintrader import futures_monitor, move_log, news, pressure, pulse, watch
from wintrader.config import AppConfig


def events(frame: pd.DataFrame, prices: dict[int, float], now: int) -> list[dict[str, Any]]:
    """Combine items received within one minute. No publication-time backdating."""
    if frame.empty:
        return []
    groups: dict[int, list[Any]] = {}
    for item in frame.sort_values("published", ascending=False).itertuples():
        seen = max(item.first_seen, item.published)
        origin = int(seen.timestamp()) // 60 * 60 + 60
        if now - 86400 < origin <= now and (seen - item.published).total_seconds() <= 7200:
            groups.setdefault(origin, []).append(item)
    result = []
    for t in sorted(groups, reverse=True):
        items = groups[t]
        windows = {}
        for h, step in pulse.STEPS.items():
            if t + step > now or t not in prices or t + step not in prices:
                continue
            controls = [
                abs(prices[t + step - d * 86400] / prices[t - d * 86400] - 1)
                for d in range(1, 29)
                if t - d * 86400 in prices and t + step - d * 86400 in prices
            ]
            windows[h] = dict(
                move=prices[t + step] / prices[t] - 1,
                n=len(controls),
                normal=sum(controls) / len(controls) if controls else None,
            )
        result.append(
            dict(
                origin=t,
                count=len(items),
                title=items[0].title,
                link=items[0].link,
                source=items[0].source,
                windows=windows,
            )
        )
    return result


def comparisons(pair: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name, scope in [("flow", "development"), ("flow_recent", "recent")]:
        path = Path("results") / (name + ".csv")
        if path.exists():
            with path.open(encoding="utf8") as stream:
                rows.extend(dict(r, scope=scope) for r in csv.DictReader(stream) if r["pair"] == pair)
    return rows


def observe(cfg: AppConfig, pair: str) -> dict[str, Any]:
    now = int(time.time())
    result: dict[str, Any] = dict(at=now, depth=None, shadow={}, events=[], book_test=None)
    db = cfg.data.data_dir / "pulse.sqlite"
    if not db.exists():
        return result
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result["futures"]=futures_monitor.snapshot(con,tables,pair,time.time())
        result["watch"]=watch.read(con,pair,now,{"watches","calls"}<=tables)
        if "walls" in tables:
            result["walls"]=pressure.levels(con,pair,time.time())
        if {"shadow","calls","depth"}<=tables:
            result["pressure"]=pressure.report(pressure.observations(con,pair,now))
        if "moves" in tables and "calls" in tables:
            result["moves"] = move_log.report(con, pair, now)
        if "calls" in tables:
            result["markers"] = {
                h: [dict(r) for r in con.execute(
                    """SELECT origin, p, (p>0.5)=(outcome>price) AS correct FROM calls
                    WHERE version=? AND pair=? AND horizon=? AND outcome IS NOT NULL
                    AND issued-origin BETWEEN 0 AND 10 ORDER BY origin DESC LIMIT 100""",
                    (pulse.VERSION, pair, h))]
                for h in pulse.STEPS
            }
        path = Path("results/moves.csv")
        if path.exists():
            with path.open(encoding="utf8") as stream:
                result["replay"] = [
                    r for r in csv.DictReader(stream) if r["pair"] == pair and r["period"] == "all"
                ]
        if "depth" in tables:
            row = con.execute(
                "SELECT * FROM depth WHERE pair=? ORDER BY seen DESC LIMIT 1", (pair,)
            ).fetchone()
            if row and 0 <= time.time() - row["seen"] <= 65:
                result["depth"] = dict(row)
        if "shadow" in tables:
            for h, step in pulse.STEPS.items():
                row = con.execute(
                    "SELECT * FROM shadow WHERE pair=? AND horizon=? AND origin=?",
                    (pair, h, now // step * step),
                ).fetchone()
                if row:
                    result["shadow"][h] = dict(row)
        if "closes" in tables:
            prices = dict(
                con.execute(
                    "SELECT t,price FROM closes WHERE pair=? AND t>=?", (pair, now - 29 * 86400)
                )
            )
            result["events"] = events(news.read(cfg), prices, now)
            if "depth" in tables:
                samples = con.execute(
                    """SELECT seen,imbalance FROM depth
                    WHERE pair=? AND seen>=? ORDER BY seen""",
                    (pair, now - 86400),
                )
                # Last snapshot before each minute close. No duplicate labels.
                by_close = {int(t) // 60 * 60 + 60: b for t, b in samples}
                scored = [
                    (b > 0, prices[t + 60] > prices[t])
                    for t, b in by_close.items()
                    if t in prices and t + 60 in prices and t + 60 <= now
                ]
                result["book_test"] = dict(
                    n=len(scored), right=sum(a == b for a, b in scored), up=sum(b for a, b in scored)
                )
    return result
