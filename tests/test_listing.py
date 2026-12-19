"""Searching for any Binance coin: what is listed, and what an untested coin may show."""

from __future__ import annotations

import pytest
import requests
from fastapi.testclient import TestClient

from wintrader.serve.api import create_app
from wintrader.web import listing, plain, summary

from .test_plain import NOW, feed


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
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW))
    body = client.get("/api/simple/DOGEUSDT").json()
    assert (body["symbol"], body["tested"], body["action"]) == ("DOGE/USDT", False, "wait")
    for h in body["horizons"]:
        # Past results belong to the tested coins and must never be quoted for another one.
        assert h["range"] is h["worst"] is h["past"] is h["range_tested"] is None
        assert h["total"] > 0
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
    assert [{v["timeframe"] for v in h["checks"]} for h in out] == [{"15m", "1h"}, {"1h"}, set()]
    assert out[2]["lean"] == "mixed" and out[2]["typical_move"] > 0
    # A tested coin with missing history is still refused.
    with pytest.raises(ValueError, match="Incomplete"):
        plain._view(c, "BTC/USDT", NOW)
    days = 0.01
    assert plain._view(c, "NEW/USDT", NOW)["horizons"][2]["typical_move"] is None
