"""The price range on the simple view's cards. It adapts to volatility.

It replaced the plain 720-bar range after the replay in scripts/range_history.py. Both
are still recorded live, side by side. Rules and results: docs/RESEARCH_LOG.md (2026-12-17).
"""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import pulse

VERSION = "adaptive-1"
FRAMES = ("15m", "1h", "4h")
START = int(datetime(2026, 12, 18, tzinfo=UTC).timestamp())
END = int(datetime(2027, 2, 12, tzinfo=UTC).timestamp())
DAY = 86400
BARS = 722
MIN_RECORDED, MIN_GAIN = 0.6, 0.02
TABLE = """CREATE TABLE IF NOT EXISTS ranges(version TEXT, pair TEXT, horizon TEXT,
    origin INTEGER, issued REAL, low REAL, high REAL,
    PRIMARY KEY(version,pair,horizon,origin))"""


def adaptive_range(close: pd.Series) -> tuple[float, float]:
    """10th to 90th percentile of past returns, each divided by the volatility known
    before it, then scaled to volatility now. ``close`` ends at the latest closed bar."""
    if len(close) != BARS or not np.isfinite(close).all() or close.min() <= 0:
        raise ValueError(f"Expected {BARS} valid closed prices")
    r = close.pct_change(fill_method=None)
    size = r.abs()
    scale = (sum(size.rolling(n).mean() for n in (8, 48, 192)) / 3).clip(lower=1e-8)
    low, high = np.quantile((r / scale.shift()).iloc[-529:], [0.1, 0.9]) * scale.iloc[-1]
    price = float(close.iloc[-1])
    return price * (1 + max(-0.999999, float(low))), price * (1 + float(high))


def record(db: Path, pair: str, horizon: str, close: pd.Series, origin: int) -> None:
    """Save the trial range for the bar that just closed. The first one saved is final."""
    if horizon not in FRAMES or int(close.index[-1]) != origin:
        return
    low, high = adaptive_range(close.tail(BARS))
    with sqlite3.connect(db) as con:
        con.execute(TABLE)
        con.execute("INSERT OR IGNORE INTO ranges VALUES(?,?,?,?,?,?,?)",
                    (VERSION, pair, horizon, origin, time.time(), low, high))


def paired(con: sqlite3.Connection, start: int = START, end: int = END) -> pd.DataFrame:
    """Finished candles where both ranges were issued within 10 seconds of the close."""
    return pd.read_sql_query(
        """SELECT c.pair, c.horizon, c.origin, c.price, c.outcome,
        c.price*(1+c.low) AS old_low, c.price*(1+c.high) AS old_high,
        r.low AS new_low, r.high AS new_high
        FROM ranges r JOIN calls c USING(pair, horizon, origin)
        WHERE r.version=? AND c.version=? AND c.outcome IS NOT NULL
        AND c.origin>=? AND c.target<=?
        AND r.issued-r.origin BETWEEN 0 AND 10 AND c.issued-c.origin BETWEEN 0 AND 10""",
        con, params=(VERSION, pulse.VERSION, start, end))


def loss(d: pd.DataFrame, side: str) -> pd.Series:
    """80% interval score relative to price: width plus ten times any miss."""
    low, high, y = d[f"{side}_low"], d[f"{side}_high"], d.outcome
    miss = (low - y).clip(lower=0) + (y - high).clip(lower=0)
    return (high - low + 10 * miss) / d.price


def judge(d: pd.DataFrame, horizon: str, pairs: list[str], start: int = START, end: int = END
          ) -> dict[str, object]:
    """Apply the registered pass rule to one timeframe."""
    d = d[d.horizon == horizon]
    days = (end - start) // DAY
    expected = (end - start) // pulse.STEPS[horizon]
    recorded = min(int((d.pair == p).sum()) / expected for p in pairs)
    if recorded < MIN_RECORDED:
        return {"horizon": horizon, "recorded": recorded, "passed": False,
                "reason": "not enough recorded candles"}
    day = (d.origin - start) // DAY
    sums = np.zeros((days, len(pairs), 3))
    for i, p in enumerate(pairs):
        mine = d.pair == p
        for k, v in enumerate((loss(d, "old"), loss(d, "new"), pd.Series(1.0, d.index))):
            np.add.at(sums[:, i, k], day[mine].to_numpy(), v[mine].to_numpy())

    def gain(total: np.ndarray) -> np.ndarray:
        mean = total[..., :2] / total[..., 2:]
        return np.asarray(1 - mean[..., 1].mean(axis=-1) / mean[..., 0].mean(axis=-1))

    rng = np.random.default_rng(17)
    first = rng.integers(0, days - 6, size=(4000, days // 7))
    boot = gain(sums[first[:, :, None] + np.arange(7)].sum(axis=(1, 2)))
    inside = (d.outcome >= d.new_low) & (d.outcome <= d.new_high)
    by_coin = inside.groupby(d.pair).mean()
    total = float(gain(sums.sum(axis=0)))
    low = float(np.quantile(boot, 0.025))
    passed = (total >= MIN_GAIN and low > 0 and 0.75 <= inside.mean() <= 0.85
              and bool(by_coin.between(0.70, 0.90).all()))
    return {"horizon": horizon, "recorded": recorded, "gain": total, "gain_low": low,
            "inside": float(inside.mean()),
            "inside_now": float(((d.outcome >= d.old_low) & (d.outcome <= d.old_high)).mean()),
            "inside_by_coin": by_coin.round(3).to_dict(), "passed": bool(passed)}
