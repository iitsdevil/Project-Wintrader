"""Plain-language wording on the site."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from wintrader.web import summary
from wintrader.web.explain import drivers, duration, feature_label, span, verdict


@pytest.mark.parametrize(("name", "words"), [
    ("ret_1", "price change over the last hour"),
    ("ret_72", "price change over the last 3 days"),
    ("htf4h_ret_1", "price change over the last 4 hours"),
    ("ref_ret_1", "BTC's price change over the last hour"),
    ("dist_high_168", "distance from the 1-week high"),
    ("htf1d_rsi_14", "RSI (14) on the daily chart"),
    ("htf4h_adx", "trend strength (ADX) on the 4-hour chart"),
    ("fear_greed_z_30", "Crypto Fear & Greed index"),
    ("funding_z_7d", "futures funding rate"),
    ("something_new_3", "something new 3"),
])
def test_feature_names_read_as_words(name, words):
    assert feature_label(name) == words


def test_durations_and_spans():
    assert [duration(h) for h in (1, 6, 24, 48, 168, 336)] == [
        "hour", "6 hours", "day", "2 days", "week", "2 weeks"]
    assert [span(h) for h in (6, 24, 168)] == ["6-hour", "1-day", "1-week"]


def test_drivers_keep_the_strongest_distinct_reasons():
    top = [{"feature": "rv_24", "contribution": 0.3}, {"feature": "rv_72", "contribution": 0.2},
           {"feature": "ret_1", "contribution": -0.1}, {"feature": "rsi_14", "contribution": 0.05},
           {"feature": "macd", "contribution": 0.01}]
    out = drivers(top, "BTC")
    assert out == [{"text": "recent volatility", "pushes": "up"},
                   {"text": "price change over the last hour", "pushes": "down"},
                   {"text": "RSI (14)", "pushes": "up"}]


def test_verdict_follows_the_distance_from_fifty_percent(cfg):
    r = cfg.regime  # medium 3%, high 8%
    assert verdict(0.505, r)["direction"] == "flat"
    assert verdict(0.52, r)["headline"] == "Slight lean up"
    assert verdict(0.45, r)["headline"] == "Leans flat or down"
    assert verdict(0.62, r)["headline"] == "Strong lean up"
    assert verdict(0.45, r)["detail"] == "55% chance the price ends flat or down."


@pytest.fixture
def exchange(monkeypatch):
    """A fake Binance with ``listed`` hourly candles, at most 1,000 per request."""
    now = 1_797_000_000 // 3600 * 3600 + 600
    state = {"listed": 5000, "fail_older": False, "calls": []}

    def get(url, params, timeout):
        state["calls"].append(params)
        if "endTime" in params and state["fail_older"]:
            raise summary.requests.ConnectionError("no route")
        last = params.get("endTime", now * 1000) // 3_600_000
        first = now // 3600 - state["listed"] + 1
        opens = [h for h in range(last - min(params["limit"], 1000) + 1, last + 1) if h >= first]
        rows = [[h * 3_600_000, "1", "2", "0.5", "1.5", "10"] for h in opens]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: rows)

    monkeypatch.setattr(summary.requests, "get", get)
    monkeypatch.setattr(summary.time, "time", lambda: now)
    monkeypatch.setattr(summary, "_cache", {})
    return state


@pytest.mark.parametrize(("listed", "expected", "requests"), [
    (5000, 1200, 2), (1100, 1100, 2), (1000, 1000, 2), (50, 50, 1)])
def test_long_charts_join_two_pages_without_a_seam(exchange, listed, expected, requests):
    exchange["listed"] = listed
    rows = summary.chart_candles("BTCUSDT", "1h", 1200)
    assert len(rows) == expected and len(exchange["calls"]) == requests
    assert {b["time"] - a["time"] for a, b in zip(rows, rows[1:], strict=False)} == {3600}
    summary.chart_candles("BTCUSDT", "1h", 1200)
    assert len(exchange["calls"]) == requests  # both pages came from memory


def test_a_failed_older_page_still_leaves_a_chart(exchange):
    exchange["fail_older"] = True
    assert len(summary.chart_candles("BTCUSDT", "1h", 1200)) == 1000
