"""The simple view: one action, three timeframes, and how often each number was right."""

from __future__ import annotations

import csv
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import pulse, range_trial
from wintrader.config import AppConfig
from wintrader.confluence import PARENTS, VOTERS, indicators
from wintrader.web import summary

FRAMES = {"15m": ("15 minutes", 15), "1h": ("1 hour", 60), "4h": ("4 hours", 240)}
INTERVAL = {15: "15m", 60: "1h", 240: "4h", 1440: "1d"}
WORDS = {"rsi": "RSI (momentum)", "macd": "MACD (momentum)", "ema20": "Price vs 20-bar average",
         "trend": "20-bar vs 50-bar average", "vwap": "Price vs average traded price",
         "flow": "Buyers vs sellers"}
BARS = 200
AGREE = 0.75  # share of checks on one side before the view says "most point up/down"
RETRY_S = 1.0
MIN_LIVE = 30  # finished calls before a live hit rate is worth quoting

# No Buy or Sell rule has passed the tests in docs/RESEARCH_LOG.md, so the answer is fixed.
# A future rule must bring its own signal. Never derive one from the checks below: when
# they agree, the next candle followed them only 47 to 50% of the time.
ACTION = "wait"


def checks(pair: str, minutes: int, now: float, partial: bool = False) -> list[dict[str, Any]]:
    """Every indicator on every timeframe, from closed candles only. With ``partial``, a
    timeframe without enough history (a newly listed coin) is left out, not refused."""
    out = []
    for parent in PARENTS[minutes]:
        name = INTERVAL[parent]
        rows = pd.DataFrame(summary.fetch_candles(pair, name, BARS, timeout_s=5, flow=True))
        rows = rows[rows.time + parent * 60 <= now]
        if len(rows) < BARS - 1 or not rows.time.diff().iloc[1:].eq(parent * 60).all():
            if partial:
                continue
            raise ValueError("Incomplete price history")
        if now - (rows.time.iloc[-1] + parent * 60) >= parent * 60:
            raise ValueError("Price history is out of date")
        bars = rows.rename(columns={"high": "hi", "low": "lo", "close": "c", "volume": "q"})
        last = indicators(bars).iloc[-1]
        out += [{"timeframe": name, "name": WORDS[v],
                 "side": int(np.sign(last[v])) if np.isfinite(last[v]) else 0} for v in VOTERS]
    return out


def lean(sides: list[int]) -> str:
    """'up' or 'down' when at least three quarters of the checks agree, else 'mixed'."""
    if not sides:
        return "mixed"
    if sides.count(1) / len(sides) >= AGREE:
        return "up"
    return "down" if sides.count(-1) / len(sides) >= AGREE else "mixed"


def past(path: Path = Path("results/lean_history.csv")) -> dict[tuple[str, str], dict[str, str]]:
    """How often the next candle followed the lean, in the 2023 to February 2026 tests."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {(r["frame"], r["lean"]): r for r in csv.DictReader(stream)}


def tested(path: Path = Path("results/range_history.csv")) -> dict[str, float]:
    """How often the price closed inside the range in the main past test."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {r["horizon"]: float(r["inside_new"]) for r in csv.DictReader(stream)
                if r["period"] == "2024-07 to 2026-02"}


def worst(path: Path = Path("results/loss_check.csv")) -> dict[tuple[str, str], dict[str, Any]]:
    """The largest loss over one full period, from any minute up to February 2026."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {(r["coin"], r["horizon"]): {"move": float(r["worst"]), "since": int(r["since"][:4])}
                for r in csv.DictReader(stream)}


def _range(db: Path, pair: str, horizon: str, now: float) -> dict[str, Any]:
    """The current likely range and the live record of earlier ones."""
    out: dict[str, Any] = {"range": None, "live": {"n": 0, "in_range": 0}}
    if not db.exists():
        return out
    step = pulse.STEPS[horizon]
    with sqlite3.connect(db) as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"calls", "ranges"} <= names:
            return out
        row = con.execute(
            """SELECT r.low,r.high,c.price,origin
            FROM ranges r JOIN calls c USING(pair,horizon,origin)
            WHERE r.version=? AND c.version=? AND pair=? AND horizon=?
            AND origin<=? AND origin>? ORDER BY origin DESC LIMIT 1""",
            (range_trial.VERSION, pulse.VERSION, pair, horizon, now, now - step)).fetchone()
        if row:
            low, high, price, origin = row
            # "down" and "up" are measured from the close the range was built on, never from
            # the live price: scripts/loss_check.py shows they then hold from any minute.
            out["range"] = {"low": low, "high": high, "down": low / price - 1,
                            "up": high / price - 1, "from": origin, "until": origin + step}
        n, inside = con.execute(
            """SELECT count(*), sum(c.outcome BETWEEN r.low AND r.high)
            FROM ranges r JOIN calls c USING(pair,horizon,origin)
            WHERE r.version=? AND c.version=? AND pair=? AND horizon=?
            AND c.outcome IS NOT NULL AND r.issued-origin BETWEEN 0 AND 10
            AND c.issued-origin BETWEEN 0 AND 10""",
            (range_trial.VERSION, pulse.VERSION, pair, horizon)).fetchone()
        out["live"] = {"n": n, "in_range": inside or 0}
    return out


def view(cfg: AppConfig, symbol: str, now: float | None = None) -> dict[str, Any]:
    """Everything the simple view shows for one coin. The candle loader refuses a request
    that crosses a minute boundary, so one refusal is retried before it is reported."""
    try:
        return _view(cfg, symbol, time.time() if now is None else now)
    except ValueError:
        time.sleep(RETRY_S)
        return _view(cfg, symbol, time.time() if now is None else now)


def _view(cfg: AppConfig, symbol: str, now: float) -> dict[str, Any]:
    pair = summary.exchange_pair(symbol)
    # The past tests cover the configured coins only, so their results are never shown
    # for another coin.
    known = symbol in cfg.data.symbols
    history, ranges, drops = (past(), tested(), worst()) if known else ({}, {}, {})
    rows = []
    for h, (label, minutes) in FRAMES.items():
        recent = summary.fetch_candles(pair, h, BARS, timeout_s=5, flow=True)
        close = pd.Series([c["close"] for c in recent if c["time"] + minutes * 60 <= now])
        votes = checks(pair, minutes, now, partial=not known)
        typical = float(close.pct_change().abs().tail(48).mean())
        side = lean([v["side"] for v in votes])
        record = history.get((h, side))
        rows.append({
            "horizon": h, "label": label, "lean": side,
            "up": sum(v["side"] > 0 for v in votes), "total": len(votes), "checks": votes,
            "typical_move": typical if np.isfinite(typical) else None,
            "past": {"right_pct": float(record["right_pct"]), "n": int(record["n"])}
            if record and side != "mixed" else None,
            "range_tested": ranges.get(h), "worst": drops.get((symbol.split("/")[0], h)),
            **(_range(cfg.data.data_dir / "pulse.sqlite", pair, h, now) if known else
               {"range": None, "live": {"n": 0, "in_range": 0}})})
    return {"symbol": symbol, "tested": known, "at": now, "cost": pulse.COST, "min_live": MIN_LIVE,
            "action": ACTION, "horizons": rows}
