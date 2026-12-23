"""Live headlines: parsing, coin tags, write-once storage, and the site endpoint."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from wintrader import news

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Bitcoin tops $50K as ETF inflows jump</title>
  <link>https://a.example/btc-50k</link><pubDate>Mon, 14 Dec 2026 13:22:54 +0000</pubDate></item>
<item><title><![CDATA[Solana <b>DEX</b> volume hits record; SOL up 8%]]></title>
  <link>https://a.example/sol</link><pubDate>Mon, 14 Dec 2026 12:00:00 +0000</pubDate></item>
<item><title>No link here</title><pubDate>Mon, 14 Dec 2026 11:00:00 +0000</pubDate></item>
<item><title>Bad date</title><link>https://a.example/x</link><pubDate>someday</pubDate></item>
<item><title>Script link</title><link>javascript:alert(1)</link>
  <pubDate>Mon, 14 Dec 2026 10:00:00 +0000</pubDate></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Ether staking update</title><link href="https://b.example/eth"/>
  <updated>2026-12-14T09:30:00Z</updated></entry></feed>"""


@pytest.fixture()
def c(cfg, tmp_path):
    return cfg.model_copy(update={"news": cfg.news.model_copy(update={
        "store": tmp_path / "headlines.parquet",
        "feeds": {"A": "https://a.example/rss", "B": "https://b.example/atom"}})})


def test_feeds_are_parsed_and_unsafe_or_broken_items_dropped():
    items = news.parse_feed(RSS, "A")
    assert [i["link"] for i in items] == ["https://a.example/btc-50k", "https://a.example/sol"]
    assert items[1]["title"] == "Solana DEX volume hits record; SOL up 8%"  # tags stripped
    assert items[0]["published"] == pd.Timestamp("2026-12-14 13:22:54", tz="UTC")
    (atom,) = news.parse_feed(ATOM, "B")
    assert atom["link"] == "https://b.example/eth"
    assert atom["published"] == pd.Timestamp("2026-12-14 09:30", tz="UTC")


def test_coin_tags_need_whole_words_and_capital_tickers(cfg):
    coins = cfg.news.coins
    assert news.tag_coins("Bitcoin and Ether rally", coins) == ["BTC", "ETH"]
    assert news.tag_coins("SOL up 8% while ETH stalls", coins) == ["ETH", "SOL"]
    assert news.tag_coins("Solo traders console themselves", coins) == []  # 'sol' in words
    assert news.tag_coins("sol is Spanish for sun", coins) == []  # ticker needs capitals
    assert news.tag_coins("Jupiter DEX launches perps", coins) == ["JUP"]


def test_collect_stores_each_headline_once_with_the_time_it_was_first_seen(c, monkeypatch):
    feeds = {"A": RSS, "B": ATOM}

    def fake_fetch(name, url, timeout):
        if feeds[name] is None:
            return name, [], "ConnectionError"
        return name, news.parse_feed(feeds[name], name), None

    monkeypatch.setattr(news, "_fetch", fake_fetch)
    t1 = pd.Timestamp("2026-12-14 13:30", tz="UTC")
    out = news.collect(c, t1)
    assert out == {"added": 3, "sources": {"A": "ok", "B": "ok"}}
    stored = news.read(c)
    assert list(stored["link"]) == ["https://a.example/btc-50k", "https://a.example/sol",
                                    "https://b.example/eth"]  # newest first
    assert (stored["first_seen"] == t1).all()
    assert stored.set_index("link").loc["https://a.example/sol", "coins"] == "SOL"

    feeds["B"] = None  # one source down: the other still works, nothing is lost
    out = news.collect(c, t1 + pd.Timedelta(minutes=10))
    assert out == {"added": 0, "sources": {"A": "ok", "B": "ConnectionError"}}
    again = news.read(c)
    assert len(again) == 3 and (again["first_seen"] == t1).all()  # never overwritten


def test_latest_refreshes_only_when_stale_and_filters_by_coin(c, monkeypatch):
    calls = []
    monkeypatch.setattr(news, "_fetch", lambda n, u, t: (calls.append(n) or (n, news.parse_feed(
        RSS if n == "A" else ATOM, n), None)))
    news._last_collect.clear()
    t = pd.Timestamp("2026-12-14 13:30", tz="UTC")
    first = news.latest(c, None, 10, t)
    assert len(first["items"]) == 3 and first["status"] == {"A": "ok", "B": "ok"}
    news.latest(c, None, 10, t + pd.Timedelta(minutes=1))  # fresh enough: no new fetch
    assert len(calls) == 2
    sol = news.latest(c, "SOL", 10, t + pd.Timedelta(minutes=2))
    assert [i["link"] for i in sol["items"]] == ["https://a.example/sol"]
    assert sol["items"][0]["coins"] == ["SOL"]
    news.latest(c, None, 10, t + pd.Timedelta(minutes=10))  # stale: fetched again
    assert len(calls) == 4


def test_two_programs_never_write_the_news_file_at_once(tmp_path):
    store = tmp_path / "headlines.parquet"
    code = ("import sqlite3, sys; con = sqlite3.connect(sys.argv[1], timeout=0); "
            "con.execute('BEGIN IMMEDIATE')")
    other = [sys.executable, "-c", code, str(store.with_suffix(".lock"))]
    with news._exclusive(store):
        blocked = subprocess.run(other, capture_output=True, text=True)
    assert blocked.returncode != 0 and "locked" in blocked.stderr
    assert subprocess.run(other).returncode == 0
