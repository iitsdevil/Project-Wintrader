"""Answers from memory, the tightening range on the cards, the scoreboard and the market list."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest
import requests

from wintrader import closing_range, learned_range, pulse, range_trial
from wintrader.web import listing, plain, summary

from .test_plain import CALLS

SLOT = 1_797_000_000 // 14400 * 14400 + 3600 * 2  # an hour that is not a 4-hour open


@pytest.fixture
def clock(monkeypatch):
    now = [SLOT + 100.0]
    monkeypatch.setattr(plain.time, "time", lambda: now[0])
    monkeypatch.setattr(plain, "_views", {})
    monkeypatch.setattr(plain, "_busy", {})
    return now


def test_memory_never_outlives_a_new_range(cfg, clock, monkeypatch):
    calls = []

    def view(cfg, symbol):
        calls.append(symbol)
        return {"basis": "own", "n": len(calls), "horizons": [{"range": 1}]}

    class Now:  # run the background refresh at once
        def __init__(self, target, daemon):
            self.start = target

    monkeypatch.setattr(plain, "view", view)
    monkeypatch.setattr(plain.threading, "Thread", Now)
    assert plain.quick_view(cfg, "BTC/USDT")["n"] == 1
    clock[0] += 5
    assert plain.quick_view(cfg, "BTC/USDT")["n"] == 1
    clock[0] += 10  # old, still usable: answered at once, and refreshed behind it
    assert plain.quick_view(cfg, "BTC/USDT")["n"] == 1 and len(calls) == 2
    clock[0] = SLOT + 299
    assert plain.quick_view(cfg, "BTC/USDT")["n"] == 3
    clock[0] = SLOT + 301  # a 5-minute close passed: two seconds old is already too old
    assert plain.quick_view(cfg, "BTC/USDT")["n"] == 4
    assert plain.quick_view(cfg, "SOL/USDT")["n"] == 5


def test_a_failed_load_is_reported_and_not_remembered(cfg, clock, monkeypatch):
    def down(*_):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(plain, "view", down)
    for _ in range(2):
        with pytest.raises(requests.ConnectionError):
            plain.quick_view(cfg, "BTC/USDT")


def test_recorder_saves_tighter_ranges_once_and_only_for_running_candles(tmp_path):
    db = tmp_path / "pulse.sqlite"
    at = SLOT + 1500  # 25 minutes into the hour, 10 into the quarter
    index = at - 300 * np.arange(747, -1, -1)
    gen = np.random.default_rng(3)
    five = pd.Series(100 * np.exp(np.cumsum(gen.normal(0, 0.001, 748))), index=index)
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        for h in ("15m", "1h"):  # 4h has no opening range, so it gets no tighter one
            o = at // pulse.STEPS[h] * pulse.STEPS[h]
            con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                        (learned_range.VERSION, "BTCUSDT", h, o, o + 2, five[o] * 0.99,
                         five[o] * 1.01))
    closing_range.record(db, "BTCUSDT", five, at)
    closing_range.record(db, "BTCUSDT", five * 2, at)
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT horizon, low, high FROM closing ORDER BY horizon").fetchall()
    assert [r[0] for r in rows] == ["15m", "1h"]
    for h, low, high in rows:
        assert low < five[at] < high and high - low < 0.02 * five[at // pulse.STEPS[h]
                                                                 * pulse.STEPS[h]]
    hour = at // 3600 * 3600
    assert plain._tightened(db, "BTCUSDT", "1h", hour, at + 5)["at"] == at
    assert plain._tightened(db, "BTCUSDT", "1h", hour, at - 5) is None  # not yet known then
    assert plain._tightened(db, "BTCUSDT", "1h", hour + 3600, at + 3605) is None


def test_scoreboard_counts_every_finished_range_made_on_time(cfg, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    assert plain.score(c, "BTC/USDT") == []
    with sqlite3.connect(tmp_path / "pulse.sqlite") as con:
        con.execute(range_trial.TABLE)
        con.execute(CALLS)
        for i, (late, outcome) in enumerate([(3, 100.5), (3, 103.0), (90, 100.0), (3, None)]):
            t = SLOT + 3600 * i
            con.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?)",
                        (pulse.VERSION, "BTCUSDT", "1h", t, 100.0, outcome, t))
            con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                        (learned_range.VERSION, "BTCUSDT", "1h", t, t + late, 99.0, 101.0))
    hour = next(r for r in plain.score(c, "BTC/USDT") if r["horizon"] == "1h")
    assert (hour["n"], hour["in_range"]) == (2, 1)
    assert [r["inside"] for r in hour["recent"]] == [True, False]


def test_page_claims_about_tighter_ranges_match_the_test():
    d = pd.read_csv("results/closing_range/decide.csv")
    whole = d[d["slice"] == "all"].set_index(["group", "horizon"])
    assert set(plain.tested_closing()) == {("own", "15m"), ("own", "1h"), ("own", "4h"),
                                           ("others", "1h"), ("others", "4h")}
    assert not whole.passed["others", "15m"]
    for key, inside in plain.tested_closing().items():
        assert 0.77 <= inside <= 0.83
        assert whole.width_pct[key] < 0.7 * whole.opening_width_pct[key]


def test_mood_is_relative_to_the_last_week():
    gen = np.random.default_rng(5)
    r = gen.normal(0, 0.005, 199)
    calm, wild = r.copy(), r.copy()
    calm[-8:] *= 0.05
    wild[-8:] *= 8
    assert plain._mood(pd.Series(np.exp(np.cumsum(calm))))["name"] == "calm"
    assert plain._mood(pd.Series(np.exp(np.cumsum(wild))))["name"] == "stormy"
    assert plain._mood(pd.Series(np.ones(20))) is None


def test_market_list_leaves_out_pegged_coins(monkeypatch):
    monkeypatch.setattr(listing, "_market", (0.0, []))
    monkeypatch.setattr(listing, "coins", lambda: [
        {"name": n, "pair": n + "USDT", "symbol": n + "/USDT", "full": ""}
        for n in ("BTC", "DOGE", "USDC")])

    class Reply:
        def raise_for_status(self):
            return None

        def json(self):
            return [{"symbol": s, "openPrice": o, "lastPrice": "11", "lowPrice": "9",
                     "highPrice": "12", "quoteVolume": v} for s, o, v in
                    (("DOGEUSDT", "10", "5"), ("BTCUSDT", "22", "9"), ("USDCUSDT", "11", "99"),
                     ("ETHBTC", "1", "50"))]

    monkeypatch.setattr(listing.requests, "get", lambda *a, **k: Reply())
    got = listing.market()
    assert [r["name"] for r in got] == ["BTC", "DOGE"]
    assert [r["change"] for r in got] == pytest.approx([-0.5, 0.1])


def test_stock_tokens_are_not_treated_as_coins(monkeypatch):
    monkeypatch.setattr(listing, "_coins", [{"name": "NVDAB", "full": "NVIDIA (bStocks)"},
                                            {"name": "SHIB", "full": "SHIBA INU"}])
    assert not listing.ordinary("NVDAB") and listing.ordinary("SHIB")


def test_candles_reuse_one_connection_pool():
    assert summary._http.get_adapter("https://api.binance.com").max_retries.total == 1
