"""Every coin Binance trades against USDT, for the search box.

Only the configured coins have tested ranges and a live record. The others get a price, a
chart and the indicator checks, and nothing about them is recorded.
"""

from __future__ import annotations

import threading
import time

import requests

API = "https://api.binance.com/api/v3/"
NAMES = "https://www.binance.com/bapi/asset/v2/public/asset/asset/get-all-asset"
TTL_S = 3600.0
RETRY_S = 60.0  # wait this long before asking again after a failed refresh
_lock = threading.Lock()
_coins: list[dict[str, str]] = []
_next = 0.0


def _names() -> dict[str, str]:
    """Full names such as Dogecoin. This address is undocumented, so it is optional."""
    try:
        resp = requests.get(NAMES, timeout=10)
        resp.raise_for_status()
        return {a["assetCode"]: a["assetName"] for a in resp.json()["data"]}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {}


def _load() -> list[dict[str, str]]:
    info = requests.get(API + "exchangeInfo", timeout=20, params={
        "permissions": "SPOT", "symbolStatus": "TRADING", "showPermissionSets": "false"})
    info.raise_for_status()
    day = requests.get(API + "ticker/24hr", params={"type": "MINI"}, timeout=20)
    day.raise_for_status()
    traded = {t["symbol"]: float(t["quoteVolume"]) for t in day.json()}
    names = _names()
    coins = [{"name": s["baseAsset"], "pair": s["symbol"],
              "symbol": f"{s['baseAsset']}/USDT", "full": names.get(s["baseAsset"], "")}
             for s in info.json()["symbols"]
             if s["quoteAsset"] == "USDT" and s["isSpotTradingAllowed"]]
    if not coins:
        raise ValueError("Binance returned no coins")
    return sorted(coins, key=lambda c: -traded.get(c["pair"], 0.0))


def coins() -> list[dict[str, str]]:
    """All tradable USDT coins, most traded first. An older list beats none."""
    global _coins, _next
    with _lock:
        if time.time() >= _next:
            try:
                _coins, _next = _load(), time.time() + TTL_S
            except (requests.RequestException, ValueError, KeyError):
                if not _coins:
                    raise
                _next = time.time() + RETRY_S
        return _coins


def find(pair: str) -> str | None:
    """'dogeusdt' -> 'DOGE/USDT', or None when Binance does not trade it."""
    wanted = pair.replace("/", "").replace("-", "").upper()
    return next((c["symbol"] for c in coins() if c["pair"] == wanted), None)
