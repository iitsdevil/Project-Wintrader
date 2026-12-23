"""Searching for any Binance coin: what is listed, and what an untested coin may show."""

from __future__ import annotations

import sys

import pytest
import requests
from fastapi.testclient import TestClient

from wintrader.serve.api import create_app
from wintrader.web import listing, plain, summary

from .test_plain import NOW, feed


@pytest.fixture(autouse=True)
def forget(monkeypatch):
    """Nothing remembered from one test may answer another."""
    monkeypatch.setattr(plain, "_verdicts", {})
    monkeypatch.setattr(plain, "_views", {})
    monkeypatch.setattr(listing, "_market", (0.0, []))


def coin(base, quote="USDT", spot=True):
    return {"symbol": base + quote, "baseAsset": base, "quoteAsset": quote,
            "isSpotTradingAllowed": spot}


@pytest.fixture
def binance(monkeypatch):
    """A fake Binance. Set ``down`` to the part of an address that should fail."""
    state = {"down": None, "calls": 0}

    def get(url, params=None, timeout=None):
        state["calls"] += 1
        if state["down"] and state["down"] in url:
            raise requests.ConnectionError("no route")
        body = ({"symbols": [coin("PEPE"), coin("BTC"), coin("DOGE"), coin("ETH", "BTC"),
                             coin("OFF", spot=False)]} if "exchangeInfo" in url else
                [{"symbol": "BTCUSDT", "quoteVolume": "9"},
                 {"symbol": "DOGEUSDT", "quoteVolume": "5"}]
                if "ticker" in url else
                {"data": [{"assetCode": "DOGE", "assetName": "Dogecoin"}]})

        class Reply:
            def raise_for_status(self):
                return None

            def json(self):
                return body
        return Reply()

    monkeypatch.setattr(listing.requests, "get", get)
    monkeypatch.setattr(listing, "_coins", [])
    monkeypatch.setattr(listing, "_next", 0.0)
    return state


def test_only_tradable_usdt_coins_most_traded_first(binance):
    assert [c["name"] for c in listing.coins()] == ["BTC", "DOGE", "PEPE"]
    assert listing.coins()[1] == {"name": "DOGE", "pair": "DOGEUSDT", "symbol": "DOGE/USDT",
                                  "full": "Dogecoin"}
    assert binance["calls"] == 3  # the second call came from memory
    assert listing.find("doge-usdt") == "DOGE/USDT"
    assert listing.find("ETHBTC") is listing.find("OFFUSDT") is None


def test_names_are_optional_and_an_old_list_survives_an_outage(binance, monkeypatch):
    binance["down"] = "bapi"
    assert {c["full"] for c in listing.coins()} == {""}
    binance["down"] = "exchangeInfo"
    monkeypatch.setattr(listing, "_next", 0.0)
    assert len(listing.coins()) == 3
    monkeypatch.setattr(listing, "_coins", [])
    monkeypatch.setattr(listing, "_next", 0.0)
    with pytest.raises(requests.ConnectionError):
        listing.coins()


def test_any_listed_coin_opens_but_nothing_about_it_is_recorded(cfg, binance, monkeypatch, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    client = TestClient(create_app(c))
    monkeypatch.setattr(plain.time, "time", lambda: NOW)
    monkeypatch.setattr(plain, "MIN_DAILY_MOVE", 0.001)  # the fake feed is calm
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW))
    body = client.get("/api/simple/DOGEUSDT").json()
    assert (body["symbol"], body["tested"], body["action"]) == ("DOGE/USDT", False, "wait")
    assert body["basis"] == "similar"
    for h in body["horizons"]:
        # Results of the configured coins must never be quoted for another one.
        assert h["worst"] is None and h["live"]["n"] == 0
        assert h["range_tested"] == plain.tested_elsewhere()[h["horizon"]]
        assert h["range"]["low"] < h["range"]["high"] and h["range"]["until"] > NOW
    assert len(client.get("/api/candles/DOGEUSDT?interval=1h").json()) == 300
    assert client.get("/api/simple/NOPEUSDT").status_code == 404
    assert client.get("/api/candles/OFFUSDT").status_code == 404
    # The recorded estimates stay limited to the configured coins.
    for path in ("pulse/DOGEUSDT/1h", "evidence/DOGEUSDT", "overview/DOGEUSDT"):
        assert client.get("/api/" + path).status_code == 404
    assert not list(tmp_path.rglob("pulse.sqlite"))


def test_a_new_coin_shows_what_its_history_allows(cfg, monkeypatch, tmp_path):
    full = feed(NOW)
    days = 20  # listed this many days ago

    def young(pair, interval, limit, **kwargs):
        rows = full(pair, interval, limit, **kwargs)
        return [r for r in rows if r["time"] > NOW - days * 86400] or rows[-1:]

    monkeypatch.setattr(summary, "fetch_candles", young)
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    out = plain._view(c, "NEW/USDT", NOW)["horizons"]
    assert out[3]["typical_move"] > 0
    assert all(h["range"] is h["range_tested"] is None for h in out)
    # A tested coin with missing history is still refused.
    with pytest.raises(ValueError, match="Incomplete"):
        plain._view(c, "BTC/USDT", NOW)
    days = 0.01
    assert plain._view(c, "NEW/USDT", NOW)["horizons"][3]["typical_move"] is None


def test_a_searched_coins_range_uses_closed_candles_only(monkeypatch):
    before = plain._range_now(feed(NOW)("DOGEUSDT", "1h", 724), "1h", NOW)
    assert before == plain._range_now(feed(NOW, last_factor=3)("DOGEUSDT", "1h", 724), "1h", NOW)
    assert before["from"] <= NOW < before["until"]
    rows = feed(NOW)("DOGEUSDT", "1h", 724)
    assert plain._range_now(rows[:300] + rows[301:], "1h", NOW) is None  # a gap
    assert plain._range_now(rows[5:], "1h", NOW) is None  # too short
    assert plain._range_now(feed(NOW, shift=2)("DOGEUSDT", "1h", 726), "1h", NOW) is None  # stale


def test_only_coins_like_the_tested_ones_get_a_range(monkeypatch):
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW))
    assert not plain.like_tested("DOGE/USDT", NOW)  # this feed moves under 0.5% a day
    monkeypatch.setattr(plain, "MIN_DAILY_MOVE", 0.001)
    plain._verdicts.clear()
    assert plain.like_tested("DOGE/USDT", NOW) and plain.like_tested("JUP/USDT", NOW)
    for coin in ("USDC", "FDUSD", "PAXG", "WBTC", "BTCUP", "ETHDOWN"):
        assert not plain.like_tested(coin + "/USDT", NOW)
    plain._verdicts.clear()
    monkeypatch.setattr(summary, "fetch_candles", lambda *a, **k: feed(NOW)(*a)[-300:])
    assert not plain.like_tested("DOGE/USDT", NOW)
    # The same coins are left out here and in the test that supports the range.
    sys.path.insert(0, "scripts")
    import broad_data

    assert set(broad_data.MONEY) == listing.PEGGED
    for coin in ("BTCUP", "ETHDOWN", "EOSBULL", "XRPBEAR", "JUP", "SYRUP", "DOGE"):
        assert listing.ordinary(coin) != broad_data.leveraged(coin)
