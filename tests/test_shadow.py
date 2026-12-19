import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_resume_only_active_registration(worker, monkeypatch, tmp_path):
    import focus15_resume as startup

    calls = []
    monkeypatch.setattr(startup.subprocess, "Popen", lambda cmd, cwd: calls.append((cmd, cwd)))
    monkeypatch.setattr(startup.time, "time", lambda: 1000.0)
    startup.resume_shadow(tmp_path)
    assert not calls
    (tmp_path / "data").mkdir()
    db = sqlite3.connect(tmp_path / "data/focus15-shadow.sqlite")
    _, end = worker.register(db, "v1", 100.0)
    db.close()
    stop = tmp_path / "reports/focus15-shadow/stop"
    stop.parent.mkdir(parents=True)
    stop.touch()
    startup.resume_shadow(tmp_path)
    assert not calls
    stop.unlink()
    startup.resume_shadow(tmp_path)
    assert len(calls) == 1 and calls[0][0][-1] == "resume"
    monkeypatch.setattr(startup.time, "time", lambda: end + 1.0)
    startup.resume_shadow(tmp_path)
    assert len(calls) == 1


def test_frozen_scores_match_offline_backtest(worker):
    cache = Path("reports/focus15-review/2026.parquet")
    paths = {p: Path(f"reports/magnitude/{p}-1m.parquet") for p in worker.trial.PAIRS}
    if not cache.exists() or not all(p.exists() for p in paths.values()):
        pytest.skip("Desktop replay caches unavailable")
    replay = pd.read_parquet(cache)
    t = replay.index.max()
    assert t < pd.Timestamp("2026-02-14", tz="UTC")
    bars = {p: pd.read_parquet(path).loc[:t].tail(36 * 1440) for p, path in paths.items()}
    signals = {p: dict(usable=False) for p in bars}
    pred = worker.Candidates().predict(bars, int(t.timestamp()), signals, {})
    for i, p in enumerate(bars):
        sample = replay.loc[replay.coin == i]
        old = sample.loc[t]
        rows = pred[p][1]
        assert rows["focus"][0] == pytest.approx(old.focus, abs=1e-7)
        assert rows["range"][0] == pytest.approx(old.ranges, abs=1e-7)
        assert rows["range"][2] == pytest.approx(old.ranges_threshold)
        assert rows["range_watch"][2] == pytest.approx(sample.ranges.iloc[-1345:-1].quantile(0.8))
        assert rows["pressure"] == rows["range"]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import focus15_shadow

    return focus15_shadow


def test_book_trade_sign_and_asof(worker):
    from shadow_stream import Tape, adjusted

    t = Tape()
    book = dict(bids=[[100 - i, 4] for i in range(20)], asks=[[101 + i, 1] for i in range(20)])
    for i in range(60):
        ts = 836 + i
        t.add("depth20", dict(book, lastUpdateId=i), ts)
        t.add("aggTrade", dict(a=i, T=ts * 1000, m=i % 4 == 0, p="100", q="2"), ts + 0.1)
    s = t.snapshot(900)
    assert s["usable"] and s["samples"] == 60 and s["flow"] == 0.5 and s["book"] > 0
    assert s["buy"] == 9000 and s["sell"] == 3000
    t.add("aggTrade", dict(a=60, T=895000, m=True, p=100, q=10000), 896)
    assert t.snapshot(900) == s
    assert adjusted(0.2, s) > 0.2 > adjusted(0.2, dict(s, flow=-0.5))
    assert adjusted(0.2, t.snapshot(1100)) == 0.2
    with pytest.raises(ValueError):
        t.add("depth20", dict(book, lastUpdateId=61, bids=[[200, 1]] * 20), 899)


def test_atomic_deadline_summary_and_delayed_credits(worker, tmp_path):
    from shadow_models import decide
    from shadow_report import publish, results

    db = sqlite3.connect(":memory:")
    start, end = worker.register(db, "v1", 100.0)
    assert start == 900
    pairs = worker.trial.PAIRS
    signals = {p: dict(usable=p != pairs[2]) for p in pairs}
    raw = dict(focus=(0.6, 0.5, 0.4), range=(0.3, 0.5, 0.4), pressure=(0.4, 0.5, 0.4))
    pred = {p: (100.0, decide(p, raw, {})) for p in pairs}
    assert not worker.issue(db, start, pred, signals, lambda: 911.0)
    assert not db.execute("SELECT * FROM signals").fetchall()
    assert worker.issue(db, start, pred, signals, lambda: 905.0)
    assert not worker.issue(db, start, pred, signals, lambda: 906.0)
    worker.trial.settle(db, 1800, lambda p, t: 100.5 if p == pairs[0] else 100.0, lambda: 1801.0)
    assert not any(worker.credits(db, 1800).values())
    balance = worker.credits(db, 2700)
    assert balance[pairs[0], "range"] == 0 and balance[pairs[1], "range"] == 1
    rows = results(db).set_index(["sample", "pair", "model"])
    assert rows.loc[("All", "All", "focus"), "false_alerts"] == 2
    assert rows.loc[("Feed", "All", "range"), "settled"] == 2
    publish(db, tmp_path, worker.Stream(), "Test", "")
    assert (tmp_path / "index.html").exists()
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM signals")
    db.close()


def test_exact_cumulative_policy(worker):
    from shadow_models import decide

    from wintrader.focus_review import constrained

    db = sqlite3.connect(":memory:")
    start, _ = worker.register(db, "v1", 100.0)
    pairs = worker.trial.PAIRS
    rng = np.random.default_rng(3)
    n = 120
    y = rng.integers(0, 2, size=n)
    scores = rng.random((n, 3))
    for i in range(n):
        t = start + 900 * i
        raw = {k: (scores[i, j], 0.7, 0.5) for j, k in enumerate(("focus", "range", "pressure"))}
        balance = worker.credits(db, t)
        pred = {p: (100.0, decide(p, raw, balance)) for p in pairs}
        signals = {p: dict(usable=True) for p in pairs}
        assert worker.issue(db, t, pred, signals, lambda t=t: t + 1.0)
        worker.trial.settle(
            db, t, lambda p, target: 100.0 + y[(target - start) // 900 - 1], lambda t=t: t + 2.0
        )
    index = pd.date_range("2025", periods=n, freq="15min", tz="UTC")
    alerts = scores[:, :, None] > np.array([0.7, 0.5])
    for j, name in enumerate(("range", "pressure"), 1):
        actual = np.array(
            [
                db.execute(
                    "SELECT alert FROM issued WHERE pair=? AND model=? ORDER BY origin",
                    (pairs[0], name + t),
                ).fetchall()
                for t in ("", "_watch")
            ]
        )[:, :, 0].T
        np.testing.assert_array_equal(actual, constrained(index, y, alerts[:, 0], alerts[:, j]))
    db.close()
