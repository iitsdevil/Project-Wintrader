import sqlite3

import pandas as pd
import pytest

from wintrader.pulse import estimate, snapshot


def bars():
    return [{"time": i * 60, "close": 100 + i % 7} for i in range(725)]


def test_causal_and_immutable(tmp_path):
    rows = bars()
    db = tmp_path / "calls.db"
    t = 722 * 60
    a = snapshot(rows, "BTCUSDT", "1m", db, t)
    rows[722]["close"] = 987
    assert snapshot(rows, "BTCUSDT", "1m", db, t + 59) == a
    b = snapshot(rows, "BTCUSDT", "1m", db, t + 60)
    assert b["n"] == 1
    assert b["up"] == 1 and b["flat"] == 0
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT outcome FROM calls ORDER BY origin").fetchall() == [
            (987,),
            (None,),
        ]
    s = pd.DataFrame(rows).close
    assert estimate(s).iloc[0].p == a["p"]
    assert a["decision"] == "Wait"


def test_gap_and_expiry(tmp_path):
    rows = bars()
    for invalid in (rows[:-2], rows[:500] + rows[501:]):
        with pytest.raises(ValueError):
            snapshot(invalid, "SOLUSDT", "1m", tmp_path / "d", 725 * 60)


def test_late_calls_excluded(tmp_path):
    db = tmp_path / "calls.db"
    snapshot(bars(), "BTCUSDT", "1m", db, 722 * 60 + 11)
    assert snapshot(bars(), "BTCUSDT", "1m", db, 723 * 60)["n"] == 0


def test_flat_is_distinct_from_down(tmp_path):
    rows = bars()
    db = tmp_path / "calls.db"
    rows[722]["close"] = rows[721]["close"]
    rows[723]["close"] = 90
    for count in (722, 723, 724):
        result = snapshot(rows, "JUPUSDT", "1m", db, count * 60)
    assert (result["n"], result["flat"], result["up"]) == (2, 1, 0)
