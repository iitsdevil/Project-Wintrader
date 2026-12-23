"""Practice trading with pretend money. Nothing here can reach an exchange account.

A buy walks the sell orders in Binance's live book and a sell walks the buy orders, so a large
order gets a worse average price, as a real one would. The spread is in that price; the fee is
added once per side. Prices are fetched when the order is made and never taken from the page.
Trades cannot be changed. Starting over opens a new account and keeps the old one. No forecast,
rule or trial reads this file.
"""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import requests

from wintrader import pulse

API = "https://api.binance.com/api/v3/"
START_CASH = 10_000.0
FEE = pulse.COST / 2  # per side
MIN_USD, MAX_USD = 10.0, 1e6
MAX_WAIT_S = 5.0  # a slower answer is too old to trade on
MIN_SALES = 30  # below this the page says it is too early to judge
BENCHMARK = "BTCUSDT"
Quotes = dict[str, tuple[float, float, float]]  # pair -> (bid, ask, amount wanted at the bid)
Book = dict[str, list[tuple[float, float]]]

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts(id INTEGER PRIMARY KEY, opened REAL NOT NULL,
    cash REAL NOT NULL);
CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY, account INTEGER NOT NULL
    REFERENCES accounts(id), key TEXT NOT NULL UNIQUE, at REAL NOT NULL, pair TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('buy','sell')), qty REAL NOT NULL CHECK(qty>0),
    price REAL NOT NULL CHECK(price>0), fee REAL NOT NULL CHECK(fee>=0),
    btc REAL NOT NULL CHECK(btc>0));
"""
for _table in ("accounts", "trades"):
    for _verb in ("UPDATE", "DELETE"):
        SCHEMA += (f"CREATE TRIGGER IF NOT EXISTS {_table}_{_verb} BEFORE {_verb} ON {_table} "
                   "BEGIN SELECT RAISE(ABORT,'Practice trades are permanent'); END;\n")


class Refused(ValueError):
    """An order that cannot be filled. The message is shown on the page."""


@contextmanager
def _open(db: Path) -> Iterator[sqlite3.Connection]:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=10, isolation_level=None)
    try:
        con.executescript(SCHEMA)
        con.execute("BEGIN IMMEDIATE")
        if con.execute("SELECT 1 FROM accounts").fetchone() is None:
            con.execute("INSERT INTO accounts(opened,cash) VALUES(?,?)", (time.time(), START_CASH))
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def _get(path: str, params: dict[str, Any]) -> Any:
    started = time.monotonic()
    resp = requests.get(API + path, params=params, timeout=MAX_WAIT_S)
    resp.raise_for_status()
    body = resp.json()
    if time.monotonic() - started > MAX_WAIT_S:
        raise ValueError("The price took too long to arrive")
    return body


def book(pair: str) -> Book:
    """The live order book: bids from the highest, asks from the lowest, as (price, amount)."""
    body = _get("depth", {"symbol": pair, "limit": 500})
    out = {s: [(float(p), float(q)) for p, q in body[s]] for s in ("bids", "asks")}
    for side, way in (("bids", -1), ("asks", 1)):
        prices = [p for p, _ in out[side]]
        if not prices or not all(math.isfinite(x) and x > 0 for row in out[side] for x in row) \
                or any((b - a) * way <= 0 for a, b in zip(prices, prices[1:], strict=False)):
            raise ValueError("Invalid order book")
    if out["bids"][0][0] >= out["asks"][0][0]:
        raise ValueError("Crossed order book")
    return out


def quotes(pairs: list[str]) -> Quotes:
    """The best buy and sell price of each pair, in one request."""
    if not pairs:
        return {}
    listed = "[" + ",".join(f'"{p}"' for p in sorted(pairs)) + "]"
    try:
        rows = _get("ticker/bookTicker", {"symbols": listed})
    except requests.HTTPError:
        if len(pairs) == 1:
            return {}
        # One coin that Binance no longer lists must not hide the price of the others.
        return {k: v for p in pairs for k, v in quotes([p]).items()}
    out = {r["symbol"]: (float(r["bidPrice"]), float(r["askPrice"]), float(r["bidQty"]))
           for r in rows}
    return {p: v for p, v in out.items() if 0 < v[0] <= v[1] and math.isfinite(v[1])}


def fill(levels: list[tuple[float, float]], usd: float | None = None,
         qty: float | None = None) -> tuple[float, float]:
    """(amount of coin, average price) for spending ``usd`` or selling ``qty`` down the book."""
    got = spent = 0.0
    for price, size in levels:
        left = usd - spent if usd is not None else ((qty or 0.0) - got) * price
        if size * price >= left:
            got, spent = got + left / price, spent + left
            return (got if qty is None else qty), spent / got
        got, spent = got + size, spent + size * price
    raise Refused("That order is too large for this coin right now. Try a smaller amount.")


def _replay(con: sqlite3.Connection) -> dict[str, Any]:
    """Cash, holdings and finished sales of the current account, worked out from its trades."""
    account, opened, cash = con.execute(
        "SELECT id,opened,cash FROM accounts ORDER BY id DESC LIMIT 1").fetchone()
    state: dict[str, Any] = {"account": account, "opened": opened, "start": cash, "cash": cash,
                             "held": {}, "fees": 0.0, "sales": 0, "wins": 0, "trades": [],
                             "first_btc": None}
    held = state["held"]
    for at, pair, side, qty, price, fee, btc in con.execute(
            "SELECT at,pair,side,qty,price,fee,btc FROM trades WHERE account=? ORDER BY id",
            (account,)):
        have, cost = held.get(pair, (0.0, 0.0))
        gain = None
        if side == "buy":
            state["cash"] -= qty * price + fee
            held[pair] = (have + qty, cost + qty * price + fee)
        else:
            part = min(1.0, qty / have)
            gain = qty * price - fee - cost * part
            state["cash"] += qty * price - fee
            state["sales"] += 1
            state["wins"] += gain > 0
            if qty >= have:
                del held[pair]
            else:
                held[pair] = (have - qty, cost * (1 - part))
        state["cash"] = max(0.0, state["cash"])  # rounding below a trillionth of a dollar
        state["fees"] += fee
        state["first_btc"] = state["first_btc"] or btc
        state["trades"].append({"at": at, "pair": pair, "side": side, "qty": qty,
                                "price": price, "fee": fee, "gain": gain})
    return state


def trade(db: Path, pair: str, side: str, key: str, usd: float | None = None,
          share: float | None = None,
          get_book: Callable[[str], Book] = book,
          get_quotes: Callable[[list[str]], Quotes] = quotes) -> None:
    """Buy for ``usd`` dollars, fee included, or sell ``share`` of what is held. The same
    ``key`` twice is one order, so a double click never trades twice."""
    if side not in ("buy", "sell") or not 8 <= len(key) <= 64:
        raise Refused("That order is not valid.")
    if side == "buy" and not (usd is not None and MIN_USD <= usd <= MAX_USD):
        raise Refused(f"Enter an amount from ${MIN_USD:,.0f} to ${MAX_USD:,.0f}.")
    if side == "sell" and not (share is not None and 0 < share <= 1):
        raise Refused("Choose how much to sell.")
    with _open(db) as con:
        # Before asking for a price: a repeat of a finished order must not report a failure.
        if con.execute("SELECT 1 FROM trades WHERE key=?", (key,)).fetchone():
            return
    levels = get_book(pair)
    btc = levels["asks"][0][0] if pair == BENCHMARK else get_quotes([BENCHMARK])[BENCHMARK][1]
    with _open(db) as con:
        if con.execute("SELECT 1 FROM trades WHERE key=?", (key,)).fetchone():
            return
        state = _replay(con)
        if side == "buy":
            assert usd is not None
            if usd > state["cash"] + 0.005:
                raise Refused(f"You only have ${state['cash']:,.2f} of practice money left.")
            usd = min(usd, state["cash"])
            qty, price = fill(levels["asks"], usd=usd / (1 + FEE))
        else:
            assert share is not None
            have = state["held"].get(pair, (0.0, 0.0))[0]
            if have <= 0:
                raise Refused("You don't hold any of this coin.")
            qty, price = fill(levels["bids"], qty=have if share == 1 else have * share)
        con.execute("INSERT INTO trades(account,key,at,pair,side,qty,price,fee,btc) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (state["account"], key, time.time(), pair, side, qty, price,
                     qty * price * FEE, btc))


def restart(db: Path) -> None:
    """Open a fresh account. The old one and its trades stay in the file."""
    with _open(db) as con:
        if con.execute("SELECT 1 FROM trades WHERE account=(SELECT MAX(id) FROM accounts)"
                       ).fetchone():
            con.execute("INSERT INTO accounts(opened,cash) VALUES(?,?)", (time.time(), START_CASH))


def _sale(pair: str, qty: float, live: Quotes, get_book: Callable[[str], Book]) -> float | None:
    """What selling ``qty`` now would pay after the fee. More than the best buyer wants means
    walking the book, so the page never promises more than a sale would give."""
    if pair not in live:
        return None
    bid, _, wanted = live[pair]
    if qty > wanted:
        try:
            bid = fill(get_book(pair)["bids"], qty=qty)[1]
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None
    return qty * bid * (1 - FEE)


def report(db: Path, get_quotes: Callable[[list[str]], Quotes] = quotes,
           get_book: Callable[[str], Book] = book) -> dict[str, Any]:
    """The account as the page shows it. Anything that needs a missing price is None."""
    with _open(db) as con:
        state = _replay(con)
        earlier = con.execute("SELECT COUNT(*)-1 FROM accounts").fetchone()[0]
    wanted = set(state["held"]) | ({BENCHMARK} if state["first_btc"] else set())
    try:
        live = get_quotes(sorted(wanted))
    except (requests.RequestException, ValueError, KeyError, TypeError):
        live = {}
    holdings, value = [], state["cash"]
    for pair, (qty, cost) in state["held"].items():
        now = _sale(pair, qty, live, get_book)
        value = None if now is None or value is None else value + now
        holdings.append({"pair": pair, "name": pair.removesuffix("USDT"), "qty": qty,
                         "cost": cost, "value": now, "gain": None if now is None else now - cost})
    btc = live.get(BENCHMARK)
    hold = (state["start"] / (1 + FEE) / state["first_btc"] * btc[0] * (1 - FEE)
            if state["first_btc"] and btc else None)
    return {"start": state["start"], "opened": state["opened"], "cash": state["cash"],
            "value": value, "gain": None if value is None else value - state["start"],
            "btc_gain": None if hold is None else hold - state["start"],
            "fees": state["fees"], "fee": FEE, "sales": state["sales"], "wins": state["wins"],
            "min_sales": MIN_SALES, "min_usd": MIN_USD, "holdings": holdings,
            "count": len(state["trades"]), "trades": state["trades"][:-51:-1],
            "earlier_accounts": earlier}
