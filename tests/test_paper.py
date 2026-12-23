"""Practice trading: real costs, no invented prices, permanent trades, one trade per click."""

from __future__ import annotations

import sqlite3
import threading

import pytest
import requests
from fastapi.testclient import TestClient

from wintrader import paper
from wintrader.serve.api import create_app

BOOKS = {"BTCUSDT": {"bids": [(99.0, 1e6)], "asks": [(100.0, 1e6)]},
         "SOLUSDT": {"bids": [(9.0, 100.0), (8.0, 1000.0)], "asks": [(10.0, 10.0), (12.0, 1000.0)]}}


@pytest.fixture
def db(tmp_path):
    return tmp_path / "paper.sqlite"


def tops(books=BOOKS):
    return lambda pairs: {p: (books[p]["bids"][0][0], books[p]["asks"][0][0],
                              books[p]["bids"][0][1]) for p in pairs}


def order(db, pair="BTCUSDT", side="buy", key="key-0001", books=BOOKS, **kwargs):
    paper.trade(db, pair, side, key, get_book=books.__getitem__, get_quotes=tops(books), **kwargs)


def report(db, books=BOOKS):
    return paper.report(db, tops(books), books.__getitem__)


def test_a_round_trip_by_hand(db):
    order(db, usd=1001.0)  # $1,000 of coin at 100 and a $1 fee
    r = report(db)
    assert r["cash"] == pytest.approx(8999.0) and r["fees"] == pytest.approx(1.0)
    assert r["holdings"][0]["qty"] == pytest.approx(10.0)
    # 10 coins at the 99 bid, less 0.1%: 989.01. So 11.99 is lost at once.
    assert r["holdings"][0]["value"] == pytest.approx(989.01)
    assert r["gain"] == pytest.approx(-11.99)
    order(db, side="sell", key="key-0002", share=1.0)
    r = report(db)
    assert r["holdings"] == [] and r["cash"] == pytest.approx(9988.01)
    assert r["trades"][0]["gain"] == pytest.approx(-11.99)
    assert r["gain"] == pytest.approx(-11.99)
    assert (r["sales"], r["wins"], r["count"]) == (1, 0, 2)
    assert r["fees"] == pytest.approx(1.99)


def test_an_unchanged_price_costs_what_the_site_quotes(db):
    flat = {"BTCUSDT": {"bids": [(100.0, 1e6)], "asks": [(100.0, 1e6)]}}
    order(db, usd=1000.0, books=flat)
    assert -report(db, flat)["gain"] / 1000 == pytest.approx(paper.pulse.COST, rel=0.01)


def test_large_orders_get_a_worse_price_and_impossible_ones_are_refused(db):
    # $100 at 10, then $120 at 12: 20 coins for $220.
    assert paper.fill(BOOKS["SOLUSDT"]["asks"], usd=220.0) == pytest.approx((20.0, 11.0))
    assert paper.fill(BOOKS["SOLUSDT"]["bids"], qty=200.0) == pytest.approx((200.0, 8.5))
    with pytest.raises(paper.Refused, match="too large"):
        paper.fill(BOOKS["SOLUSDT"]["asks"], usd=1e5)


def test_the_page_never_promises_more_than_a_sale_would_give(db):
    order(db, "SOLUSDT", usd=2000.0)  # about 168 coins, but the best buyer only wants 100
    before = report(db)
    order(db, "SOLUSDT", "sell", "key-0002", share=1.0)
    after = report(db)
    assert before["holdings"][0]["value"] < before["holdings"][0]["qty"] * 9.0 * 0.999
    assert before["value"] == pytest.approx(after["cash"])
    # A coin that nobody would buy in full, or whose book is missing, has no value to show.
    order(db, "SOLUSDT", key="key-0003", usd=2000.0)
    assert paper.report(db, tops(), lambda p: {"bids": [(9.0, 1.0)], "asks": []})["value"] is None
    assert paper.report(db, tops(), lambda p: {})["value"] is None


def test_a_repeated_order_succeeds_even_if_the_price_is_gone(db):
    order(db, usd=100.0)

    def down(pair):
        raise requests.ConnectionError
    paper.trade(db, "BTCUSDT", "buy", "key-0001", usd=100.0, get_book=down)
    assert report(db)["count"] == 1


def test_profit_uses_the_average_cost(db):
    order(db, usd=1001.0)
    up = {"BTCUSDT": {"bids": [(200.0, 1e6)], "asks": [(200.0, 1e6)]}}
    order(db, key="key-0002", usd=2002.0, books=up)  # 20 coins held for $3,003
    order(db, side="sell", key="key-0003", share=0.5, books=up)
    r = report(db, up)
    assert r["trades"][0]["gain"] == pytest.approx(10 * 200 * 0.999 - 1501.5)
    assert r["wins"] == 1 and r["holdings"][0]["cost"] == pytest.approx(1501.5)
    # Holding Bitcoin: 10000 / 1.001 / 100 coins, now 200 each less the fee.
    assert r["btc_gain"] == pytest.approx(10000 / 1.001 * 2 * 0.999 - 10000)


def test_all_the_cash_and_all_the_coins_leave_exactly_nothing(db):
    order(db, usd=3333.33)
    order(db, key="key-0002", usd=report(db)["cash"])
    assert report(db)["cash"] == pytest.approx(0, abs=1e-9)
    for i in range(3):
        order(db, side="sell", key=f"sell-000{i}", share=1 / 3)
    order(db, side="sell", key="sell-all", share=1.0)
    assert report(db)["holdings"] == []


@pytest.mark.parametrize("bad", [
    {"usd": 9.99}, {"usd": float("nan")}, {"usd": float("inf")}, {"usd": -50.0}, {},
    {"usd": 10000.02}, {"side": "sell", "share": 1.0}, {"side": "sell", "share": 1.5},
    {"side": "sell", "share": 0.0}, {"side": "short", "usd": 50.0}, {"usd": 50.0, "key": "x"}])
def test_bad_orders_change_nothing(db, bad):
    with pytest.raises(paper.Refused):
        order(db, **bad)
    r = report(db)
    assert r["cash"] == paper.START_CASH and r["count"] == 0


def test_the_same_click_trades_once_even_at_the_same_moment(db):
    errors = []

    def click(key, usd):
        try:
            order(db, key=key, usd=usd)
        except paper.Refused:
            errors.append(key)

    jobs = [threading.Thread(target=click, args=("same-click", 100.0)) for _ in range(6)]
    jobs += [threading.Thread(target=click, args=(f"rival-{i}00", 6000.0)) for i in range(4)]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    r = report(db)
    # One of the four $6,000 orders fits, and the cash never goes below zero.
    assert r["count"] == 2 and len(errors) == 3 and r["cash"] == pytest.approx(3900)


def test_trades_are_permanent_and_starting_over_keeps_them(db):
    order(db, usd=500.0)
    with sqlite3.connect(db) as con:
        for sql in ("UPDATE trades SET price=1", "DELETE FROM trades", "DELETE FROM accounts",
                    "UPDATE accounts SET cash=1"):
            with pytest.raises(sqlite3.IntegrityError, match="permanent"):
                con.execute(sql)
    paper.restart(db)
    paper.restart(db)  # an unused account is not replaced
    r = report(db)
    assert (r["cash"], r["count"], r["earlier_accounts"]) == (paper.START_CASH, 0, 1)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM trades").fetchone() == (1,)


def test_missing_prices_show_nothing_instead_of_an_old_number(db):
    order(db, usd=500.0)
    r = paper.report(db, lambda pairs: {})
    assert r["value"] is r["gain"] is r["btc_gain"] is r["holdings"][0]["value"] is None
    assert r["cash"] == pytest.approx(9500)

    def down(pairs):
        raise requests.ConnectionError
    assert paper.report(db, down)["value"] is None


@pytest.mark.parametrize("bad", [
    {"bids": [], "asks": [["1", "1"]]}, {"bids": [["2", "1"]], "asks": [["1", "1"]]},
    {"bids": [["1", "nan"]], "asks": [["2", "1"]]},
    {"bids": [["1", "1"]], "asks": [["3", "1"], ["2", "1"]]}])
def test_a_broken_book_is_never_traded_on(monkeypatch, bad):
    monkeypatch.setattr(paper, "_get", lambda *_: bad)
    with pytest.raises(ValueError):
        paper.book("BTCUSDT")


def test_a_slow_price_is_refused(monkeypatch):
    class Reply:
        def raise_for_status(self): ...
        def json(self): return {}
    clock = iter([0.0, 5.1])
    monkeypatch.setattr(paper.requests, "get", lambda *a, **k: Reply())
    monkeypatch.setattr(paper.time, "monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="too long"):
        paper.book("BTCUSDT")


def test_one_delisted_coin_does_not_hide_the_others(monkeypatch):
    def get(path, params):
        if "GONE" in params["symbols"]:
            raise requests.HTTPError("400")
        return [{"symbol": "BTCUSDT", "bidPrice": "99", "askPrice": "100", "bidQty": "3"}]
    monkeypatch.setattr(paper, "_get", get)
    assert paper.quotes(["BTCUSDT", "GONEUSDT"]) == {"BTCUSDT": (99.0, 100.0, 3.0)}


def test_the_site_trades_refuses_and_survives_an_outage(cfg, monkeypatch, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    client = TestClient(create_app(c))
    monkeypatch.setattr(paper, "quotes", lambda pairs: {})
    monkeypatch.setattr(paper.trade, "__defaults__", (None, None, BOOKS.__getitem__, tops()))
    monkeypatch.setattr(paper.report, "__defaults__", (lambda pairs: {}, BOOKS.__getitem__))
    body = {"pair": "BTCUSDT", "side": "buy", "usd": 100, "key": "click-01", "price": 1}
    assert client.get("/api/paper").json()["cash"] == paper.START_CASH
    done = client.post("/api/paper/trade", json=body)
    assert done.status_code == 200 and done.json()["trades"][0]["price"] == 100.0
    big = client.post("/api/paper/trade", json={**body, "usd": 99999, "key": "click-02"})
    assert big.status_code == 409 and "practice money" in big.json()["detail"]
    other = {"sec-fetch-site": "cross-site"}
    assert client.post("/api/paper/trade", json=body, headers=other).status_code == 403
    assert client.post("/api/paper/restart", headers=other).status_code == 403

    def down(pair):
        raise requests.ConnectionError
    monkeypatch.setattr(paper.trade, "__defaults__", (None, None, down, tops()))
    lost = client.post("/api/paper/trade", json={**body, "key": "click-03"})
    assert lost.status_code == 502 and "nothing was traded" in lost.json()["detail"]
    assert client.get("/api/paper").json()["count"] == 1
    assert client.post("/api/paper/restart").json()["count"] == 0
    assert not list(tmp_path.rglob("pulse.sqlite"))


def test_no_forecast_or_trial_reads_the_practice_account():
    from pathlib import Path
    users = {p.name for p in Path("src/wintrader").rglob("*.py")
             if "paper.sqlite" in p.read_text(encoding="utf8")
             or "import paper" in p.read_text(encoding="utf8")
             or " paper," in p.read_text(encoding="utf8")}
    assert users == {"__init__.py"}
