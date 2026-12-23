"""Every coin Binance trades against USDT, for the search box.

Only the configured coins have their own tests and a live record. No forecast for the
others is recorded; only practice trades you make yourself are (wintrader.paper). Ordinary
ones with enough history get the range tested in scripts/many_coins.py.
"""

from __future__ import annotations

import re
import threading
import time

import requests

API = "https://api.binance.com/api/v3/"
NAMES = "https://www.binance.com/bapi/asset/v2/public/asset/asset/get-all-asset"
TTL_S = 3600.0
MARKET_S = 20.0  # how long prices for the market list are kept
RETRY_S = 60.0  # wait this long before asking again after a failed refresh
# Coins tied to a currency, gold or another coin. None were in the many-coin test.
PEGGED = frozenset("""USDC BUSD TUSD USDP PAX USDS USDSB SUSD DAI UST USTC FDUSD USDE USD1 XUSD BFUSD
    RWUSD RLUSD U FRAX AEUR EUR EURI GBP AUD BKRW KGST PAXG XAUT WBTC WBETH BNSOL BETH""".split())
_lock = threading.Lock()
_coins: list[dict[str, str]] = []
_next = 0.0
_market: tuple[float, list[dict[str, float | str]]] = (0.0, [])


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


def ordinary(coin: str) -> bool:
    """False for pegged coins and leveraged tokens, chosen as in scripts/broad_data.py, and for
    tokens that follow a stock or fund. No stock was in any test here."""
    if any(c["name"] == coin and "(bStocks)" in c["full"] for c in _coins):
        return False
    leveraged = coin not in {"JUP", "SYRUP"} and re.search(r"(UP|DOWN|BULL|BEAR)$", coin)
    return coin not in PEGGED and not leveraged


def market(limit: int = 100) -> list[dict[str, float | str]]:
    """Price and 24-hour change of the most traded ordinary coins. Facts, not forecasts."""
    global _market
    if time.time() - _market[0] < MARKET_S:
        return _market[1]
    known = {c["pair"]: c for c in coins() if ordinary(c["name"])}
    day = requests.get(API + "ticker/24hr", params={"type": "MINI"}, timeout=10)
    day.raise_for_status()
    rows = [t for t in day.json() if t["symbol"] in known and float(t["openPrice"]) > 0]
    rows.sort(key=lambda t: -float(t["quoteVolume"]))
    out: list[dict[str, float | str]] = []
    for t in rows[:limit]:
        coin, last = known[t["symbol"]], float(t["lastPrice"])
        out.append({"name": coin["name"], "pair": coin["pair"], "full": coin["full"],
                    "price": last, "change": last / float(t["openPrice"]) - 1,
                    "low": float(t["lowPrice"]), "high": float(t["highPrice"])})
    _market = (time.time(), out)
    return out
