"""The likely closing price of a candle that is already running.

A candle's opening range is fixed when it opens. Every 5 minutes after that, this gives a new
range for the same closing time, built from the price now and the time left. It narrows because
less can still happen. Rules and results: docs/RESEARCH_LOG.md (2026-12-22, "Narrower ranges").
"""

from __future__ import annotations

import json
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import learned_range, pulse, range_trial

VERSION = "closing-1"
STEP = 300
FRAMES = ("15m", "1h", "4h")
NEEDED = 193  # 5-minute closes behind each volatility reading
TABLE = Path("results/closing_range/table.json")


@lru_cache(maxsize=4)
def load(path: Path = TABLE) -> dict[str, dict[str, object]]:
    """The frozen share of the opening range left at each 5-minute step, by timeframe."""
    return dict(json.loads(path.read_text(encoding="utf8")))


def share(horizon: str, slot: int, calmer: float, path: Path = TABLE) -> float:
    """How much of the opening range remains after ``slot`` steps of 5 minutes. ``calmer`` is
    5-minute volatility now over that when the candle opened."""
    saved = load(path)[horizon]
    return float(saved["share"][slot - 1] * calmer ** saved["power"])  # type: ignore[index,operator]


def current(five: pd.Series, horizon: str, origin: int, down: float, up: float,
            path: Path = TABLE) -> dict[str, float] | None:
    """The range now for the candle that opened at ``origin`` with moves ``down`` and ``up``.
    ``five`` holds closed 5-minute prices by close time. None before the first step, or when a
    needed price is missing."""
    if horizon not in FRAMES or five.empty:
        return None
    now = int(five.index[-1])
    slot, steps = (now - origin) // STEP, pulse.STEPS[horizon] // STEP
    need = five[five.index >= origin - (NEEDED - 1) * STEP]
    if not 0 < slot < steps or len(need) != NEEDED + slot or not np.isfinite(need).all():
        return None
    if not np.all(np.diff(need.index) == STEP) or need.min() <= 0:
        return None
    scale = learned_range.base_scale(need)
    g = share(horizon, slot, float(scale.iloc[-1] / scale.loc[origin]), path)
    price = float(need.iloc[-1])
    return {"low": price * (1 + max(-0.999999, down * g)), "high": price * (1 + up * g),
            "at": now, "price": price}


SAVED = """CREATE TABLE IF NOT EXISTS closing(version TEXT, pair TEXT, horizon TEXT,
    origin INTEGER, at INTEGER, issued REAL, low REAL, high REAL,
    PRIMARY KEY(version,pair,horizon,origin,at))"""


def record(db: Path, pair: str, five: pd.Series, at: int) -> None:
    """Save the range now for every candle still running. The first one saved is final."""
    if int(five.index[-1]) != at:
        return
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute(SAVED)
        for h in FRAMES:
            origin = at // pulse.STEPS[h] * pulse.STEPS[h]
            if origin == at or origin not in five.index:
                continue
            for version in (learned_range.VERSION, range_trial.VERSION):
                row = con.execute("SELECT low, high FROM ranges WHERE version=? AND pair=? "
                                  "AND horizon=? AND origin=?",
                                  (version, pair, h, origin)).fetchone()
                if row:
                    break
            else:
                continue
            opened = float(five[origin])
            got = current(five, h, origin, row[0] / opened - 1, row[1] / opened - 1)
            if got:
                con.execute("INSERT OR IGNORE INTO closing VALUES(?,?,?,?,?,?,?,?)",
                            (VERSION, pair, h, origin, at, time.time(), got["low"], got["high"]))
