import json
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest

from wintrader import pulse, range_trial, studio


def test_flats():
    rows = [
        dict(origin=i, issued=i, target=i + 1, resolved=i + 1, price=10, outcome=y, p=0.3)
        for i, y in enumerate([10, 10, 9, 11])
    ]
    s = studio.score(rows)
    assert s["flat"] == s["changed"] == 0.5
    assert s["accuracy"] == s["nonup"] == 0.75
    assert s["pairs"] == 3 and s["up_calls"] == 0
    assert studio.score([]) == {"n": 0}


def test_adapt():
    assert studio.adapt(10, 20, [(1, -1)] * 59) == (10, 20)
    assert studio.adapt(10, 20, [(1, -1)] * 60) == (12, 18)


def test_prospective(tmp_path, monkeypatch):
    db = tmp_path / "pulse.sqlite"
    t = studio.START + 900 * 800
    pair = "BTCUSDT"
    assert not studio.report(db, [pair], "15m", t)["cards"]
    for i in range(3):
        now = t + 900 * i
        monkeypatch.setattr(time, "time", lambda n=now: n + 2)
        bars = pd.DataFrame(
            dict(
                time=np.arange(now - 722 * 900, now, 900),
                close=100 + np.sin(np.arange(i, i + 722)),
                low=97.0,
                high=103.0,
                volume=2.0,
            )
        )
        pulse.snapshot(bars.to_dict("records"), pair, "15m", db)
        bars = bars.set_index("time")
        bars.index += 900
        range_trial.record(db, pair, "15m", bars.close, now)
        studio.record(db, pair, "15m", bars)
        studio.record(db, pair, "15m", bars)

    def get():
        return studio.report(db, [pair], "15m", t + 1803)["cards"][0]

    card = get()
    json.dumps(card, allow_nan=False)
    assert card["band"]["touch"] == 1 and card["shadow"]["n"] == 2
    assert card["score"]["n"] == 2
    assert sum(card["current"]["exp"]["probs"]) == pytest.approx(1)
    with sqlite3.connect(db) as c:
        assert c.execute("select count(*) from experiments").fetchone()[0] == 3
        c.execute("update calls set issued=origin+11 where origin=?", (t,))
        c.execute("update ranges set issued=origin+11 where origin=?", (t + 900,))
    assert get()["score"]["n"] == 1 and get()["band"]["n"] == 0
    assert studio.report(db, [pair], "15m", t + 2700)["cards"][0]["current"] is None


def test_api(tmp_path, cfg):
    from fastapi.testclient import TestClient

    from wintrader.serve.api import create_app

    config = cfg.model_copy(update={"data": cfg.data.model_copy(update={"data_dir": tmp_path})})
    client = TestClient(create_app(config))
    assert client.get("/studio").status_code == 200
    assert client.get("/api/studio/1h").json()["cards"] == []
    assert client.get("/api/studio/10h").status_code == 422
    assert client.get("/api/studio/1m?days=31").status_code == 422


def test_trial_guard_and_empty_data(tmp_path):
    from scripts import studio_trial
    from wintrader import backup

    db = tmp_path / "live.sqlite"
    with sqlite3.connect(db) as con:
        assert studio_trial.judge(con, "1h", studio_trial.END - 1)["status"] == "collecting"
        con.execute(studio.SCHEMA)
        con.execute(range_trial.TABLE)
        con.execute("""CREATE TABLE calls(version,pair,horizon,origin,price,outcome,target,issued)""")
        assert studio_trial.judge(con, "1h", studio_trial.END)["status"] == "retain"
    con.close()
    backup.site_snapshot(db, tmp_path / "copies")
    backup.site_snapshot(db, tmp_path / "copies")
    copies = list((tmp_path / "copies").glob("*.sqlite"))
    assert len(copies) == 1
    with sqlite3.connect(copies[0]) as con:
        assert con.execute("select count(*) from calls").fetchone()[0] == 0
    con.close()


def test_local_questions():
    from wintrader.web.questions import topic

    assert topic("How accurate?") == "accuracy"
    assert topic("compare with bitcoin") == "compare"
    assert topic("where are the order book walls?") == "book"
    assert topic("xyz") == "unknown"
