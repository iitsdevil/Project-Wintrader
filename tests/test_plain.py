"""The simple view: no Buy without an approved rule, closed candles only, honest records."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from wintrader import pulse, range_trial
from wintrader.web import plain, summary

NOW = 1_797_000_000 // 86400 * 86400 + 10 * 3600 + 120
CALLS = """CREATE TABLE calls(version TEXT,pair TEXT,horizon TEXT,origin INTEGER,
    price REAL,outcome REAL,issued REAL)"""


def feed(now, last_factor=1.0, shift=0):
    """A fake exchange. The newest candle is still open, as on the real one."""
    steps = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}

    def fetch(pair, interval, limit, **_):
        step = steps[interval]
        newest = int(now) // step * step - shift * step
        gen = np.random.default_rng(step)
        close = 100 * np.exp(np.cumsum(gen.normal(0, 0.004, limit)))
        close[-1] *= last_factor
        return [{"time": newest - (limit - 1 - i) * step, "open": c, "high": c * 1.002,
                 "low": c * 0.998, "close": c, "volume": 10.0, "quote": 10 * c, "buy": 6.0}
                for i, c in enumerate(close)]
    return fetch


def test_missing_or_old_candles_are_refused(cfg, monkeypatch, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    monkeypatch.setattr(plain, "RETRY_S", 0)
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW, shift=3))
    with pytest.raises(ValueError, match="out of date"):
        plain.view(c, "BTC/USDT", NOW)
    monkeypatch.setattr(summary, "fetch_candles",
                        lambda *a, **k: (r := feed(NOW)(*a, **k))[:50] + r[51:])
    with pytest.raises(ValueError, match="Incomplete"):
        plain.view(c, "BTC/USDT", NOW)


def test_the_open_candle_never_changes_the_typical_move(cfg, monkeypatch, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW))
    before = plain.view(c, "BTC/USDT", NOW)
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW, last_factor=1.5))
    assert plain.view(c, "BTC/USDT", NOW) == before


def test_live_record_counts_only_finished_ranges_made_on_time(tmp_path):
    db = tmp_path / "pulse.sqlite"
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute(CALLS)
        start = NOW // 3600 * 3600
        for hours, late, outcome in [(4, 2, 100.5), (3, 2, 103.0), (2, 60, 100.5), (0, 2, None)]:
            t = start - hours * 3600
            con.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?)",
                        (pulse.VERSION, "BTCUSDT", "1h", t, 100.0, outcome, t))
            con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                        (range_trial.VERSION, "BTCUSDT", "1h", t, t + late, 99.0, 101.0))
    got = plain._range(db, "BTCUSDT", "1h", NOW)
    assert got["live"] == {"n": 2, "in_range": 1}
    assert got["range"] == pytest.approx({"low": 99.0, "high": 101.0, "down": -0.01, "up": 0.01,
                                          "from": start, "until": start + 3600})
    assert plain._range(db, "BTCUSDT", "1h", NOW + 7200)["range"] is None


def test_moves_count_from_the_close_the_range_was_built_on(tmp_path):
    db, start = tmp_path / "pulse.sqlite", NOW // 900 * 900
    with sqlite3.connect(db) as con:
        con.execute(range_trial.TABLE)
        con.execute(CALLS)
        con.execute("INSERT INTO ranges VALUES(?,?,?,?,?,?,?)",
                    (range_trial.VERSION, "JUPUSDT", "15m", start, start + 5, 0.1995, 0.2025))
    # A range whose starting price is unknown cannot say how far the price may move.
    assert plain._range(db, "JUPUSDT", "15m", NOW)["range"] is None
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO calls VALUES(?,?,?,?,?,?,?)",
                    (pulse.VERSION, "JUPUSDT", "15m", start, 0.2, None, start))
    got = plain._range(db, "JUPUSDT", "15m", NOW)["range"]
    assert (got["down"], got["up"]) == pytest.approx((-0.0025, 0.0125))


def test_page_wording_matches_the_old_data_check():
    """The calculator says 8 in 10 and 1 in 10. Those words need these numbers."""
    with Path("results/learned_range/loss_check.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert {(r["coin"], r["horizon"]) for r in rows} == {
        (c, h) for c in ("BTC", "SOL", "JUP") for h in plain.FRAMES}
    for r in rows:
        assert 0.75 <= float(r["inside"]) <= 0.85 and 0.075 <= float(r["worse"]) <= 0.125
        assert 0.15 <= float(r["dips_below"]) <= 0.25
        assert r["worst_at"] < "2026-02-14"
    # The page says the same about searched coins, on average over the 55 in that test.
    with Path("results/many_coins_summary.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["horizon"] for r in rows] == list(plain.FRAMES) == list(plain.tested_elsewhere())
    for r in rows:
        assert r["coins"] == "55" and 0.75 <= float(r["any_inside"]) <= 0.85
        assert 0.075 <= float(r["any_below"]) <= 0.125 and 0.15 <= float(r["dips_below"]) <= 0.25


def test_worst_case_is_a_past_fact_and_absent_without_the_file(tmp_path):
    drops = plain.worst()
    assert drops["BTC", "1h"]["since"] == 2021 and drops["JUP", "1h"]["since"] == 2024
    assert all(-1 < d["move"] < 0 for d in drops.values())
    assert plain.worst(tmp_path / "missing.csv") == {}


def test_one_refused_request_is_retried_but_a_second_is_reported(cfg, monkeypatch, tmp_path):
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    monkeypatch.setattr(plain, "RETRY_S", 0)
    good, left = feed(NOW), [1]

    def flaky(*args, **kwargs):
        if left[0]:
            left[0] -= 1
            raise ValueError("Minute changed during request")
        return good(*args, **kwargs)

    monkeypatch.setattr(summary, "fetch_candles", flaky)
    assert plain.view(c, "BTC/USDT", NOW)["action"] == "wait"
    left[0] = 99
    with pytest.raises(ValueError, match="Minute changed"):
        plain.view(c, "BTC/USDT", NOW)


def test_view_says_wait_and_explains_each_timeframe(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "fetch_candles", feed(NOW))
    c = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    out = plain.view(c, "BTC/USDT", NOW)
    assert out["action"] == "wait"
    assert [h["horizon"] for h in out["horizons"]] == ["5m", "15m", "1h", "4h"]
    for h in out["horizons"]:
        # The indicator checks were no better than a coin flip, so the cards leave them out.
        assert not {"lean", "checks", "up", "total", "past"} & set(h)
        assert h["typical_move"] > 0
        assert h["worst"]["move"] < 0
