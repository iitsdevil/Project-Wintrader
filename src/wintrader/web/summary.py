"""Data behind the site: the forecast for every timeframe in plain words, and price
candles from the exchange.

Forecasts come from the forecast log, exactly as they were issued; nothing is
recomputed for display. Live prices do not touch the forecast models at all: the
browser takes them straight from the exchange's public stream, and the server only
fetches recent candles to draw the chart.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from wintrader import ledger, ops
from wintrader.config import AppConfig
from wintrader.dashboard import data
from wintrader.models.gbm import quantile_columns
from wintrader.store.base import Store
from wintrader.web.explain import HORIZON_LABELS, drivers, verdict

BINANCE_REST = "https://api.binance.com/api/v3/klines"
INTERVALS = ("1m", "5m", "15m", "1h", "4h", "1d")
PAGE = 1000  # the most candles Binance returns at once
# One pool of open connections: a new one for every request costs about a third of a second.
# A connection the exchange has closed meanwhile is replaced once, without an error.
_http = requests.Session()
_http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=1))
_cache: dict[tuple[str, str, int, int | None], tuple[float, list[dict[str, float]]]] = {}
_lock = threading.Lock()


def exchange_pair(symbol: str) -> str:
    """'BTC/USDT' -> 'BTCUSDT', the exchange's own spelling."""
    return symbol.replace("/", "").upper()


def _track_record(cfg: AppConfig, store: Store, symbol: str, horizon: str, role: str
                  ) -> dict[str, Any]:
    """How the live forecasts of this model have done: a call counts as right when
    the side it leaned to (P(up) above or below 50%) is the side the price took."""
    book = ledger.read_ledger(store, symbol, horizon, role)
    done = ledger.resolved(book) if book is not None else None
    if done is None or done.empty:
        return {"resolved": 0, "right": 0, "rate": None, "enough": False}
    right = int(((done["p_up"] > 0.5) == (done["y_up"] == 1)).sum())
    h = cfg.targets.horizons[horizon]
    return {"resolved": len(done), "right": right, "rate": right / len(done),
            "enough": len(done) / h >= cfg.monitoring.live_report.min_effective_samples}


def _card(cfg: AppConfig, store: Store, row: dict[str, Any]) -> dict[str, Any]:
    horizon = row["horizon"]
    card: dict[str, Any] = {"horizon": horizon, "label": HORIZON_LABELS.get(horizon, horizon)}
    if row.get("status") != "ok":
        card.update(available=False, reason=row.get("status", "no forecast"))
        return card
    p_up = float(row["p_up"])
    qs, qcols = cfg.targets.quantiles, quantile_columns(cfg.targets.quantiles)
    lo, mid, hi = (f"price_{c}" for c in (qcols[0], qcols[len(qcols) // 2], qcols[-1]))
    card.update(
        available=True, p_up=p_up, p_down=1 - p_up, **verdict(p_up, cfg.regime),
        made_at=row["as_of"].isoformat(), target_time=row["target_time"].isoformat(),
        stale=bool(row["stale"]), price_at_forecast=row["price"],
        range_low=row[lo], range_mid=row[mid], range_high=row[hi],
        range_probability=qs[-1] - qs[0], volatility_pct=100 * float(row["vol"]),
        approved=bool(row["approved"]), trading_edge=bool(row.get("trading_edge", False)),
        model_version=int(row["version"]), role=row["role"],
        drivers=drivers(row["top_features"], (cfg.data.reference_symbol or "BTC").split("/")[0]),
        track_record=_track_record(cfg, store, row["symbol"], horizon, row["role"]),
    )
    return card


def overview(cfg: AppConfig, store: Store, symbol: str,
             now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Everything the site shows for one coin."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    try:
        bars = data.load_bars(cfg, store, symbol, cfg.data.base_timeframe)
    except FileNotFoundError:
        bars = None
    close = {symbol: bars["close"]} if bars is not None else {symbol: pd.Series(dtype=float)}
    one = cfg.model_copy(update={"data": cfg.data.model_copy(update={"symbols": [symbol]})})
    rows = data.current_forecasts(one, store, close, now).to_dict("records")
    status = ops.read_status(cfg)
    last = status.get(ops.CYCLE, {}).get("last_success")
    age = ops.age_minutes(last, now)
    return {
        "symbol": symbol, "pair": exchange_pair(symbol), "generated": now.isoformat(),
        "forecasts_running": age is not None and age <= cfg.ops.max_cycle_age_min,
        "last_update": last, "minutes_since_update": None if age is None else round(age),
        "horizons": [_card(cfg, store, r) for r in rows],
        "disclaimer": data.DISCLAIMER,
    }


def fetch_candles(pair: str, interval: str, limit: int, ttl_s: float = 10.0,
                  timeout_s: float = 10.0, flow: bool = False, before: int | None = None
                  ) -> list[dict[str, float]]:
    """Recent spot candles from Binance's public REST API (no key), cached briefly so
    several open pages do not multiply requests. ``before`` (seconds) asks for the candles
    that opened earlier than that; they are closed, so a new minute does not affect them."""
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}")
    key = (pair, interval, -limit if flow else limit, before)
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < ttl_s and (
                before is not None or int(hit[0]//60) == int(time.time()//60)):
            return hit[1]
    params: dict[str, str | int] = {"symbol": pair, "interval": interval, "limit": limit}
    if before is not None:
        params["endTime"] = before * 1000 - 1
    started = time.time()
    resp = _http.get(BINANCE_REST, params=params, timeout=timeout_s)
    resp.raise_for_status()
    candles = [{"time": int(k[0]) // 1000, "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]), "volume": float(k[5]),
                **({"quote": float(k[7]), "buy": float(k[9])} if flow else {})}
               for k in resp.json()]
    if before is None and int(started // 60) != int(time.time() // 60):
        raise ValueError("Minute changed during request")
    if (not candles and before is None) or any(
        not all(np.isfinite(v) for v in c.values())
        or not 0 < c["low"] <= min(c["open"], c["close"])
        or not max(c["open"], c["close"]) <= c["high"]
        for c in candles
    ) or any(b["time"] <= a["time"] for a,b in zip(candles, candles[1:], strict=False)):
        raise ValueError("exchange returned an invalid candle")
    with _lock:
        for old in [k for k, v in _cache.items() if started - v[0] > 300]:
            del _cache[old]  # any coin can be opened, so drop what nobody is viewing
        _cache[key] = (started, candles)
    return candles


def chart_candles(pair: str, interval: str, limit: int) -> list[dict[str, float]]:
    """Candles for the chart, with a second request when one page is not enough. If only
    the older page fails, the chart still gets the newest one."""
    newest = fetch_candles(pair, interval, min(limit, PAGE))
    if limit <= PAGE or len(newest) < PAGE:
        return newest
    try:
        older = fetch_candles(pair, interval, limit - PAGE, ttl_s=240,
                              before=int(newest[0]["time"]))
    except (requests.RequestException, ValueError):
        return newest
    return older + newest
