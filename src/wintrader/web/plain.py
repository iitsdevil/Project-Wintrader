"""The simple view: one action, four timeframes, and how often each number was right."""

from __future__ import annotations

import csv
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from wintrader import closing_range, learned_range, pulse, range_trial
from wintrader.config import AppConfig
from wintrader.web import listing, summary

FRAMES = {"5m": ("5 minutes", 5), "15m": ("15 minutes", 15), "1h": ("1 hour", 60),
          "4h": ("4 hours", 240)}
BARS = 200
# The first of these saved for the current candle is shown (docs/RESEARCH_LOG.md, 2026-12-22).
RANGES = (learned_range.VERSION, range_trial.VERSION)
# Other coins get the untrained range, only if they are like those in scripts/many_coins.py:
# every coin scored there had at least this many days of history, and none was pegged.
MIN_DAYS = 380
MIN_DAILY_MOVE = 0.005  # a typical day below this looks like a new pegged coin
FRESH_S, KEEP_S = 8.0, 20.0  # an answer this young is reused, or reused while a new one loads
RETRY_S = 1.0
MIN_LIVE = 30  # finished calls before a live hit rate is worth quoting

# No Buy or Sell rule has passed the tests in docs/RESEARCH_LOG.md, so the answer is fixed.
# A future rule must bring its own signal. Never derive one from popular indicators: when most
# of them agreed, the next candle followed only 47 to 50% of the time (results/lean_history.csv).
# The cards showed those checks until 2026-12-23.
ACTION = "wait"


def _complete(rows: list[dict[str, Any]], step: int, now: float) -> None:
    """Refuse a configured coin's history when a candle is missing or the newest is old: its
    typical move and mood would describe another moment."""
    closed = [int(r["time"]) for r in rows if r["time"] + step <= now]
    if len(closed) < BARS - 1 or not np.all(np.diff(closed) == step):
        raise ValueError("Incomplete price history")
    if now - (closed[-1] + step) >= step:
        raise ValueError("Price history is out of date")


def tested(path: Path = Path("results/range_history.csv")) -> dict[str, float]:
    """How often the price closed inside the range in the main past test."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {r["horizon"]: float(r["inside_new"]) for r in csv.DictReader(stream)
                if r["period"] == "2024-07 to 2026-02"}


def tested_learned(folder: Path = Path("results/learned_range")) -> dict[str, float]:
    """The same for the learned range, on candles its model never saw."""
    out = {}
    for path in (folder / "decide.csv", folder / "decide_5m.csv"):
        if path.exists():
            with path.open(encoding="utf8") as stream:
                out.update({r["horizon"]: float(r["inside_new"]) for r in csv.DictReader(stream)
                            if r["slice"] == "all" and r["passed"] == "True"})
    return out


def tested_elsewhere(path: Path = Path("results/many_coins_summary.csv")) -> dict[str, float]:
    """The average over many other coins, for timeframes that passed there."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {r["horizon"]: float(r["inside"]) for r in csv.DictReader(stream)
                if r["passed"] == r["calculator"] == "True"}


def tested_closing(path: Path = Path("results/closing_range/decide.csv")
                   ) -> dict[tuple[str, str], float]:
    """How often tightened ranges held, by group (own or others), where they passed."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {(r["group"], r["horizon"]): float(r["inside"]) for r in csv.DictReader(stream)
                if r["slice"] == "all" and r["passed"] == "True"}


_verdicts: dict[tuple[str, int], bool] = {}


def like_tested(symbol: str, now: float) -> bool:
    """Whether an unrecorded coin is the kind the many-coin test covered."""
    if not listing.ordinary(symbol.split("/")[0]):
        return False
    key = (symbol, int(now) // 86400)
    if key in _verdicts:
        return _verdicts[key]
    days = summary.fetch_candles(summary.exchange_pair(symbol), "1d", MIN_DAYS + 1, ttl_s=3600,
                                 timeout_s=5)
    close = pd.Series([d["close"] for d in days if d["time"] + 86400 <= now])
    _verdicts[key] = (len(close) >= MIN_DAYS
                      and float(close.pct_change().abs().median()) >= MIN_DAILY_MOVE)
    return _verdicts[key]


def _range_now(rows: list[dict[str, float]], horizon: str, now: float) -> dict[str, Any] | None:
    """The untrained range from closed candles, or None without a full, current history."""
    step = pulse.STEPS[horizon]
    close = pd.Series({int(r["time"]) + step: r["close"] for r in rows if r["time"] + step <= now})
    close = close.tail(range_trial.BARS)
    origin = int(now) // step * step
    if (len(close) != range_trial.BARS or close.index[-1] != origin
            or not np.all(np.diff(close.index) == step)):
        return None
    low, high = range_trial.adaptive_range(close)
    price = float(close.iloc[-1])
    return {"low": low, "high": high, "down": low / price - 1, "up": high / price - 1,
            "from": origin, "until": origin + step}


def worst(path: Path = Path("results/learned_range/loss_check.csv")
          ) -> dict[tuple[str, str], dict[str, Any]]:
    """The largest loss over one full period, from any minute up to February 2026."""
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as stream:
        return {(r["coin"], r["horizon"]): {"move": float(r["worst"]), "since": int(r["since"][:4])}
                for r in csv.DictReader(stream)}


def _range(db: Path, pair: str, horizon: str, now: float) -> dict[str, Any]:
    """The current likely range and the live record of earlier ones."""
    out: dict[str, Any] = {"range": None, "range_version": RANGES[0],
                           "live": {"n": 0, "in_range": 0}}
    if not db.exists():
        return out
    step = pulse.STEPS[horizon]
    with sqlite3.connect(db) as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"calls", "ranges"} <= names:
            return out
        row = None
        for version in RANGES:
            row = con.execute(
                """SELECT r.low,r.high,c.price,origin
                FROM ranges r JOIN calls c USING(pair,horizon,origin)
                WHERE r.version=? AND c.version=? AND pair=? AND horizon=?
                AND origin<=? AND origin>? ORDER BY origin DESC LIMIT 1""",
                (version, pulse.VERSION, pair, horizon, now, now - step)).fetchone()
            if row:
                out["range_version"] = version
                break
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
            (out["range_version"], pulse.VERSION, pair, horizon)).fetchone()
        out["live"] = {"n": n, "in_range": inside or 0}
    return out


def _tightened(db: Path, pair: str, horizon: str, origin: int, now: float
               ) -> dict[str, float] | None:
    """The newest saved range for the candle that is running."""
    with sqlite3.connect(db) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='closing'").fetchone():
            return None
        row = con.execute("""SELECT low, high, at FROM closing WHERE version=? AND pair=?
            AND horizon=? AND origin=? AND at<=? ORDER BY at DESC LIMIT 1""",
                          (closing_range.VERSION, pair, horizon, origin, now)).fetchone()
    return dict(zip(("low", "high", "at"), row, strict=True)) if row else None


def _mood(close: pd.Series) -> dict[str, Any] | None:
    """How large recent hourly moves are, next to the days before. A fact, not a forecast."""
    size = close.pct_change().abs().rolling(8).mean().dropna().tail(168)
    if len(size) < 100:
        return None
    rank = float((size < size.iloc[-1]).mean())
    return {"name": "calm" if rank < 1 / 3 else "stormy" if rank > 2 / 3 else "normal",
            "rank": rank}


def score(cfg: AppConfig, symbol: str, last: int = 24) -> list[dict[str, Any]]:
    """The live record of the ranges on the cards: every finished one counts, hit or miss."""
    db, pair = cfg.data.data_dir / "pulse.sqlite", summary.exchange_pair(symbol)
    out: list[dict[str, Any]] = []
    if not db.exists():
        return out
    with sqlite3.connect(db) as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"calls", "ranges"} <= names:
            return out
        for h, (label, _) in FRAMES.items():
            rows = con.execute(
                """SELECT origin, r.low, r.high, c.outcome
                FROM ranges r JOIN calls c USING(pair,horizon,origin)
                WHERE r.version=? AND c.version=? AND pair=? AND horizon=?
                AND c.outcome IS NOT NULL AND r.issued-origin BETWEEN 0 AND 10
                AND c.issued-origin BETWEEN 0 AND 10 ORDER BY origin""",
                (RANGES[0], pulse.VERSION, pair, h)).fetchall()
            hits = [low <= outcome <= high for _, low, high, outcome in rows]
            out.append({"horizon": h, "label": label, "n": len(hits), "in_range": sum(hits),
                        "recent": [{"until": r[0] + pulse.STEPS[h], "low": r[1], "high": r[2],
                                    "close": r[3], "inside": hit}
                                   for r, hit in zip(rows[-last:], hits[-last:], strict=True)]})
    return out


def _warm(pair: str, known: bool) -> None:
    """Ask for every candle set at once, so the loader's cache answers the calls that follow.
    Anything that fails here is asked for again, and reported, where it is needed."""
    wanted = [(h, BARS if known else range_trial.BARS + 2) for h in FRAMES]

    def ask(want: tuple[str, int]) -> None:
        try:
            summary.fetch_candles(pair, *want, timeout_s=5, flow=True)
        except (requests.RequestException, ValueError):
            pass

    with ThreadPoolExecutor(len(wanted)) as pool:
        list(pool.map(ask, wanted))


_views: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_busy: dict[tuple[str, str], threading.Lock] = {}


def quick_view(cfg: AppConfig, symbol: str) -> dict[str, Any]:
    """``view``, answered from memory when possible. An answer is never kept past the
    5-minute close that replaces its ranges, nor for longer than KEEP_S."""
    key = (str(cfg.data.data_dir), symbol)

    def usable(keep: float) -> dict[str, Any] | None:
        at, data = _views.get(key, (0.0, {}))
        now = time.time()
        whole = all(h["range"] for h in data["horizons"]) if data else False
        limit = keep if whole or data.get("basis") == "none" else min(keep, 2.0)
        same = int(at) // 300 == int(now) // 300
        return data if data and same and now - at < limit else None

    def load(keep: float) -> dict[str, Any]:
        with _busy.setdefault(key, threading.Lock()):
            ready = usable(keep)
            if ready is None:
                began = time.time()
                ready = view(cfg, symbol)
                for old in [k for k, v in _views.items() if began - v[0] > 300]:
                    del _views[old]
                _views[key] = (began, ready)
            return ready

    def refresh() -> None:
        try:
            load(FRESH_S)
        except (requests.RequestException, ValueError):
            pass  # the next request reports it

    if (fresh := usable(FRESH_S)) is not None:
        return fresh
    kept = usable(KEEP_S)
    if kept is None:
        return load(FRESH_S)
    if not _busy.setdefault(key, threading.Lock()).locked():
        threading.Thread(target=refresh, daemon=True).start()
    return kept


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
    # Results of the configured coins are never shown for another coin.
    known = symbol in cfg.data.symbols
    similar = not known and like_tested(symbol, now)
    _warm(pair, not similar)
    elsewhere = tested_elsewhere() if similar else {}
    drops = worst() if known else {}
    ranges = {learned_range.VERSION: tested_learned(), range_trial.VERSION: tested()}
    tight = tested_closing()
    db = cfg.data.data_dir / "pulse.sqlite"
    rows = []
    five, mood = pd.Series(dtype=float), None
    for h, (label, minutes) in FRAMES.items():
        recent = summary.fetch_candles(pair, h, range_trial.BARS + 2 if similar else BARS,
                                       timeout_s=5, flow=True)
        if known:
            _complete(recent, minutes * 60, now)
        close = pd.Series([c["close"] for c in recent if c["time"] + minutes * 60 <= now])
        if h == "5m":
            five = pd.Series({int(c["time"]) + 300: c["close"] for c in recent
                              if c["time"] + 300 <= now})
        if h == "1h":
            mood = _mood(close)
        typical = float(close.pct_change().abs().tail(48).mean())
        likely = _range(db, pair, h, now) if known else {
            "range": _range_now(recent, h, now) if h in elsewhere else None,
            "live": {"n": 0, "in_range": 0}}
        # The same candle, forecast again from the latest 5-minute close.
        tighter, held = None, tight.get(("own" if known else "others", h))
        if likely["range"] and held:
            r = likely["range"]
            tighter = (_tightened(db, pair, h, r["from"], now) if known else
                       closing_range.current(five, h, r["from"], r["down"], r["up"]))
        rows.append({
            "now": tighter, "now_tested": held if tighter else None,
            "horizon": h, "label": label,
            "typical_move": typical if np.isfinite(typical) else None,
            "range_tested": ranges[str(likely["range_version"])].get(h) if known
            else elsewhere.get(h),
            "worst": drops.get((symbol.split("/")[0], h)),
            **likely})
    # Whose tests stand behind the ranges: this coin's own, other coins', or nobody's.
    basis = "own" if known else "similar" if elsewhere else "none"
    return {"symbol": symbol, "tested": known, "basis": basis, "at": now,
            "cost": pulse.COST, "min_live": MIN_LIVE, "mood": mood,
            "action": ACTION, "horizons": rows}
