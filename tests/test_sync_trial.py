from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import focus_trial
from wintrader.surge import PAIRS


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import focus15_shadow
    import shadow_models
    import sync_report
    import sync_trial as trial

    path = tmp_path / "shadow.sqlite"
    old = sqlite3.connect(path)
    start, end = focus15_shadow.register(old, "frozen", 85499.0)
    db = sqlite3.connect(":memory:", uri=True)
    db.execute("ATTACH DATABASE ? AS shadow", (path.as_uri() + "?mode=ro",))

    def seed(last):
        return [(last - 900 * i, p, 0.4) for p in PAIRS for i in range(1350)]

    assert trial.register(db, "new", "frozen", clock=lambda: 85499.0, seed=seed) == (start, end)

    def source(t, levels, risks=None):
        if risks is None:
            risks = [0.2, 0.2, 0.2]
        observations = {}
        for p, flags, score in zip(PAIRS, levels, risks, strict=True):
            observations[p] = (
                100.0,
                {
                    m: (score, int(flags[1 if m.endswith("_watch") else 0]), 0.3)
                    for m in shadow_models.NAMES
                },
            )
        assert focus15_shadow.issue(
            old, t, observations, {p: dict(usable=True) for p in PAIRS}, clock=lambda: t + 3
        )

    def settle(t, events):
        actual = {p: 100.0 + event for p, event in zip(PAIRS, events, strict=True)}
        focus_trial.settle(old, t + 900, lambda p, _: actual[p], clock=lambda: t + 904)

    yield db, trial, sync_report, source, settle, tmp_path
    db.close()
    old.close()


def minute(t, moves=(-0.2, -0.1, -0.3)):
    index = pd.date_range(pd.Timestamp(t - 3600, unit="s", tz="UTC"), periods=62, freq="min")
    batch = {}
    for pair, move in zip(PAIRS, moves, strict=True):
        frame = pd.DataFrame(dict(close=100.0, high=100.0, low=100.0), index=index)
        frame.iloc[-1] = [100 + move, max(100.0, 100 + move), min(100.0, 100 + move)]
        batch[pair] = frame
    return batch


def test_frozen_read_only_and_deadlines(study):
    db, trial, _, source, _, _ = study
    with pytest.raises(sqlite3.OperationalError):
        db.execute("CREATE TABLE shadow.unwanted(x)")
    t = 85500
    with pytest.raises(ValueError):
        trial.register(db, "changed", "frozen")
    with pytest.raises(ValueError):
        trial.initial(db, t - 900)
    assert not trial.initial(db, t, lambda: t + 3)
    source(t, [(0, 0)] * 3)
    with pytest.raises(ValueError):
        trial.initial(db, t, lambda: t + 2)
    assert not trial.initial(db, t, iter([t + 9, t + 11]).__next__)
    assert db.execute("SELECT count(*) FROM initial").fetchone()[0] == 0
    assert trial.initial(db, t, lambda: t + 6)
    assert not trial.initial(db, t, lambda: t + 7)
    assert not trial.recheck(db, t, minute(t), lambda: t + 59)
    assert not trial.recheck(db, t, minute(t), iter([t + 61, t + 71]).__next__)
    assert trial.recheck(db, t, minute(t), lambda: t + 62)
    assert not trial.recheck(db, t, minute(t), lambda: t + 65)
    assert db.execute("SELECT sum(proposed),sum(alert) FROM recheck").fetchone() == (3, 0)
    for table in ("registration", "initial", "recheck", "warmup"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(f"DELETE FROM {table}")


def test_no_duplicates_exclude_touches_and_report_incremental_results(study):
    db, trial, report, source, settle, out = study
    t = 85500
    source(t, [(1, 1), (0, 1), (0, 1)])
    assert trial.initial(db, t, lambda: t + 5)
    batch = minute(t)
    batch[PAIRS[2]].iloc[-1, 2] = 99.5
    assert trial.recheck(db, t, batch, lambda: t + 64)
    pending = report.decisions(db)
    assert sum(r["late"] for r in pending) == 1
    assert [w["outcome"] for w in report.warning_log(pending)] == ["Pending"]
    assert sum(r["combined"] for r in pending) == 2
    assert sum(r["eligible"] for r in pending) == 1
    assert all(r["settled"] == 0 for r in report.metrics(pending, "day"))
    settle(t, [-1, -1, 0])
    report.publish(db, out, t + 906, "")
    folder = out / "daily"
    page = (folder / "1970-01-01.html").read_text(encoding="utf8")
    assert "14-minute warnings" in page and "Closed" in page
    with (folder / "1970-01-01.csv").open(newline="", encoding="utf8") as f:
        all_rows = {(r["pair"], r["model"], r["policy"]): r for r in csv.DictReader(f)}
    assert len(all_rows) == 40
    assert all_rows["all", "sync", "15m_watch"]["hits"] == "1"
    assert all_rows["all", "sync", "combined"]["hits"] == "2"
    assert all_rows["all", "sync", "14m_additional"]["hits"] == "1"
    assert all_rows["all", "sync", "14m_additional"]["mean_warning_seconds"] == "836.0"
    assert all_rows["all", "range", "15m_watch"]["false_alarms"] == "1"
    assert all_rows[PAIRS[0], "sync", "14m_additional"]["accuracy"] == ""
    assert json.loads((out / "status.json").read_text())["warnings"] == 1
    with (out / "warnings.csv").open(newline="", encoding="utf8") as f:
        (warning,) = csv.DictReader(f)
    assert warning["outcome"] == "Caught" and warning["lead_seconds"] == "836.0"
    assert warning["target_utc"] == "1970-01-02 00:00:00 UTC"
    import shadow_daily

    original = "<section><h2>Standard alerts</h2></section>"
    merged = shadow_daily.include_sync(original, folder, "1970-01-01")
    assert 'id="sync-late"' in merged and 'id="sync-watch"' in merged
    assert "1970-01-01.csv" in merged and original in merged
    assert shadow_daily.include_sync(original, folder, "1969-12-31") == original
    (folder / "1970-01-01.json").write_text("invalid")
    assert shadow_daily.include_sync(original, folder, "1970-01-01") == original


def test_no_spending_unsettled_savings_and_no_leakage(study):
    db, trial, _, source, settle, _ = study
    t = 85500
    source(t, [(0, 1)] * 3)
    assert trial.initial(db, t, lambda: t + 6)
    assert trial.recheck(db, t, minute(t, [0.1, 0.1, -0.1]), lambda: t + 63)
    settle(t, [0, 1, 0])
    assert not any(trial.credits(db, t + 900).values())
    t += 1800
    source(t, [(0, 0)] * 3)
    assert trial.initial(db, t, lambda: t + 6)
    invalid = minute(t)
    invalid[PAIRS[0]] = invalid[PAIRS[0]].iloc[1:]
    with pytest.raises(ValueError):
        trial.recheck(db, t, invalid, lambda: t + 63)
    assert trial.recheck(db, t, minute(t), lambda: t + 63)
    assert dict(db.execute("SELECT pair,alert FROM recheck WHERE origin=?", (t,))) == dict(
        zip(PAIRS, [1, 0, 1], strict=True)
    )
    assert not any(trial.credits(db, t + 900).values())
    settle(t, [1, 0, 0])
    assert trial.credits(db, t + 1800) == dict(zip(PAIRS, [1, 0, 0], strict=True))


def test_asof_quantiles_and_check_timeouts(study):
    db, trial, report, source, settle, _ = study
    t = 85500
    source(t, [(0, 1)] * 3, [0.8, 0.9, 0.7])
    assert trial.initial(db, t, lambda: t + 5)
    assert {r[0] for r in db.execute("SELECT level FROM initial")} == {0.4}
    assert not trial.recheck(db, t, minute(t), lambda: t + 71)
    settle(t, [1, 0, 1])
    rows = report.decisions(db)
    info = report.page_data(rows, "day", t, t + 900, t + 901)
    assert info["missed_checks"] == 3 and info["warnings"] == 0
    assert all(r["combined"] == r["sync_watch"] for r in rows)
    assert trial.minute_signal(minute(t)[PAIRS[0]], 100.0, t)[1] == 0.0
    invalid = minute(t)[PAIRS[0]]
    invalid.iloc[-1, 0] = np.nan
    with pytest.raises(ValueError):
        trial.minute_signal(invalid, 100.0, t)


def test_resume_existing_sync_only(study, monkeypatch):
    import focus15_resume as startup

    db, _, _, _, _, root = study
    calls = []
    monkeypatch.setattr(startup.subprocess, "Popen", lambda cmd, cwd: calls.append((cmd, cwd)))
    monkeypatch.setattr(startup.time, "time", lambda: 85500.0)
    startup.resume_sync(root)
    data = root / "data"
    data.mkdir()
    for name, schema in (("sync", "main"), ("shadow", "shadow")):
        dest = sqlite3.connect(data / f"focus15-{name}.sqlite")
        db.backup(dest, name=schema)
        dest.close()
    for name in ("sync", "shadow"):
        stop = root / "reports" / f"focus15-{name}" / "stop"
        stop.parent.mkdir(parents=True)
        stop.touch()
        startup.resume_sync(root)
        stop.unlink()
    assert not calls
    startup.resume_sync(root)
    assert len(calls) == 1 and calls[0][0][-2:] == ["scripts/focus15_sync.py", "resume"]
    monkeypatch.setattr(startup.time, "time", lambda: 99999999.0)
    startup.resume_sync(root)
    assert len(calls) == 1
