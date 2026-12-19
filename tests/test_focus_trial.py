import json
import sqlite3
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest

from wintrader import focus_trial as trial
from wintrader.surge import PAIRS

NAMES = {"focus": "New", "surge": "Existing"}


@pytest.fixture
def db():
    con = sqlite3.connect(":memory:")
    assert trial.register(con, "frozen", 801)[0] == 900
    yield con
    con.close()


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import focus15_feed
    import focus15_live_models
    import focus15_report

    return focus15_feed, focus15_live_models, focus15_report


def forecasts():
    return {
        pair: (100.0, dict(focus=(0.6 if i != 1 else 0.1, int(i != 1), 0.4), surge=(0.2, 0, 0.4)))
        for i, pair in enumerate(PAIRS)
    }


def test_registration_and_no_late_or_duplicate_issue(db):
    assert trial.register(db, "frozen", 11000)[0] == 900
    with pytest.raises(ValueError):
        trial.register(db, "different", 11000)
    for t in [899, 910.01]:
        assert not trial.record(db, 900, forecasts(), NAMES, lambda t=t: t)
    ticks = iter([909.0, 910.1])
    assert not trial.record(db, 900, forecasts(), NAMES, lambda: next(ticks))
    assert db.execute("SELECT count(*) FROM issued").fetchone()[0] == 0
    with pytest.raises(ValueError):
        trial.record(db, 0, forecasts(), NAMES, lambda: 0)
    with pytest.raises(ValueError):
        trial.record(db, 900 + 56 * 86400, forecasts(), NAMES, lambda: 900 + 56 * 86400)
    assert trial.record(db, 900, forecasts(), NAMES, lambda: 901)
    assert not trial.record(db, 900, forecasts(), NAMES, lambda: 902)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM issued")
    db.rollback()
    assert db.execute("SELECT count(*) FROM issued").fetchone()[0] == 6


def test_atomic_matching_and_delayed_settlement(db):
    calls = forecasts()
    calls[PAIRS[-1]][1].pop("surge")
    with pytest.raises(ValueError):
        trial.record(db, 900, calls, NAMES, lambda: 902)
    assert trial.record(db, 900, forecasts(), NAMES, lambda: 902)

    def close(pair, target):
        assert target == 1800
        return [100.5, 99.5, 100.499][PAIRS.index(pair)]

    assert not trial.summary(db)
    assert trial.settle(db, 1799, close, lambda: 1799) == 0
    with pytest.raises(ValueError):
        trial.settle(db, 1800, close, lambda: 1799)
    assert trial.settle(db, 3600, close, lambda: 3605) == 3
    assert trial.settle(db, 3600, close, lambda: 3606) == 0
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE outcomes SET event=0")
    db.rollback()
    metrics = {(r["pair"], r["model"]): r for r in trial.summary(db)}
    r = metrics["all", "focus"]
    assert (r["events"], r["hits"], r["false_alerts"], r["missed"]) == (2, 1, 1, 1)
    assert r["precision"] == r["recall"] == 0.5
    assert r["accuracy"] == pytest.approx(1 / 3)
    assert r["false_rate"] == 1
    assert r["brier"] == pytest.approx((0.16 + 0.81 + 0.36) / 3)
    assert metrics["all", "surge"]["precision"] is None
    assert metrics[PAIRS[2], "focus"]["recall"] is None


def test_report_excludes_pending_and_counts_outages(db, scripts, monkeypatch, tmp_path):
    report = scripts[2]
    trial.record(db, 900, forecasts(), NAMES, lambda: 902)
    monkeypatch.setattr(report.time, "time", lambda: 1820.0)
    report.publish(db, tmp_path, NAMES, "Monitoring", "")
    state = json.loads((tmp_path / "scores.json").read_text())
    assert state["metrics"] == []
    assert state["info"]["pending"] == 3
    assert state["info"]["missed_slots"] == 3
    trial.settle(db, 1800, lambda p, t: 100.0, lambda: 1820)
    report.publish(db, tmp_path, NAMES, "Monitoring", "")
    state = json.loads((tmp_path / "scores.json").read_text())
    assert state["info"]["settled"] == 3
    assert state["info"]["pending"] == 0
    assert len(state["metrics"]) == 8
    assert len(state["recent"]) == 3
    assert state["recent"][0]["target"] == "1970-01-01 00:30:00 UTC"
    daily = pd.read_csv(tmp_path / "daily.csv")
    assert daily.settled.sum() == 6 and daily.false_alerts.sum() == 2
    assert "__TRIAL_DATA__" not in (tmp_path / "index.html").read_text(encoding="utf8")


def test_feed_rejects_gaps_open_bars_and_holdout(scripts, monkeypatch, tmp_path):
    feed, models, _ = scripts
    row = [0, 10, 11, 9, 10, 5, 59999, 50, 1, 3]
    valid = feed.parse([row], 0, 60)
    assert valid.index[-1].timestamp() == 60
    for rows in [[], [row, row], [[60000, *row[1:]]], [[*row[:-1], 7]]]:
        with pytest.raises(ValueError):
            feed.parse(rows, 0, 60)
    monkeypatch.setattr(feed, "OUT", tmp_path)
    source = feed.Feed()
    with pytest.raises(ValueError):
        source.update(PAIRS[0], feed.FIRST)
    with pytest.raises(ValueError):
        source.historical_close(PAIRS[0], feed.FIRST)
    idx = pd.date_range("2026-11-16 00:01", periods=22 * 1440, freq="min", tz="UTC")
    minute = pd.DataFrame(dict.fromkeys(valid.columns, 1.0), index=idx)
    origin = int(idx[-1].timestamp())
    assert len(models.aggregate(minute, origin)) == 22 * 96
    with pytest.raises(ValueError):
        models.aggregate(minute, origin - 900)
    with pytest.raises(ValueError):
        models.aggregate(minute.drop(index=idx[-3]), origin)


def test_daily_reports_at_midnight(db, scripts, tmp_path):
    report = scripts[2]
    daily = report.focus15_daily
    origin = 86400 - 900
    calls = forecasts()
    for _, values in calls.values():
        values.update(focus_watch=values["focus"], blend_watch=values["surge"])
    names = dict(NAMES, focus_watch="New wide", blend_watch="Old wide")
    assert trial.record(db, origin, calls, names, lambda: origin + 1)
    assert trial.record(db, 86400, calls, names, lambda: 86401)
    days = daily.comparisons(db, names, 86402)
    assert [d["state"] for d in days] == ["Awaiting outcomes", "In progress"]
    assert days[0]["rows"][0]["accuracy"] is None
    assert days[0]["rows"][0]["pending"] == 3
    assert trial.settle(db, 86400, lambda p, t: 100.0, lambda: 86404) == 3
    daily.publish_days(db, tmp_path, names, 86404, report.write)
    folder = tmp_path / "daily"
    previous = pd.read_csv(folder / "1970-01-01.csv")
    totals = previous[previous.pair == "all"].set_index("model")
    assert totals.loc["focus", "accuracy"] == pytest.approx(1 / 3)
    assert totals.loc["focus", "false_alerts"] == 2
    assert totals.loc["surge", "focused_accuracy_gain_pp"] == pytest.approx(-200 / 3)
    assert totals.loc["blend_watch", "focused_false_alarms_avoided"] == -2
    assert totals.loc["focus", "missing_slots"] == 94 * 3
    today = pd.read_csv(folder / "1970-01-02.csv")
    assert today.settled.sum() == 0 and today.accuracy.isna().all()
    assert today.missing_slots.sum() == 0
    before = (folder / "1970-01-01.html").read_bytes()
    assert b'"Closed"' in before and b"__DAILY_DATA__" not in before
    assert trial.settle(db, 87300, lambda p, t: 101.0, lambda: 87302) == 3
    daily.publish_days(db, tmp_path, names, 87303, report.write)
    assert (folder / "1970-01-01.html").read_bytes() == before
    assert "1970-01-02" in (folder / "index.html").read_text(encoding="utf8")
    today = pd.read_csv(folder / "1970-01-02.csv")
    assert today.loc[today.pair == "all", "events"].eq(3).all()


def test_daily_coverage_and_catch_up(db, scripts, tmp_path):
    report = scripts[2]
    end = db.execute("SELECT finish FROM trial").fetchone()[0]
    report.focus15_daily.publish_days(db, tmp_path, NAMES, end + 86400, report.write)
    files = sorted((tmp_path / "daily").glob("*.csv"))
    assert len(files) == 57
    assert pd.read_csv(files[0]).missing_slots.iloc[0] == 95 * 3
    assert pd.read_csv(files[1]).missing_slots.iloc[0] == 96 * 3
    assert pd.read_csv(files[-1]).missing_slots.iloc[0] == 3
    assert pd.read_csv(files[-1]).accuracy.isna().all()


def test_sign_in_resumes_only_registered_active_trial(scripts, tmp_path, monkeypatch):
    import focus15_forward as worker
    import focus15_resume as startup

    (tmp_path / ".git").mkdir()
    head = tmp_path / ".git" / "HEAD"
    head.write_text("ref: refs/heads/codex/wintrader-studio")
    monkeypatch.setattr(startup, "__file__", str(tmp_path / "scripts" / "focus15_resume.py"))
    path = tmp_path / "ledger.sqlite"
    stop = tmp_path / "stop"
    called = []
    monkeypatch.setattr(worker, "DB", path)
    monkeypatch.setattr(worker, "OUT", tmp_path)
    monkeypatch.setattr(worker, "STOP", stop)
    monkeypatch.setattr(worker, "check_branch", lambda: None)
    monkeypatch.setattr(worker, "exclusive", nullcontext)
    monkeypatch.setattr(worker, "version", lambda: "frozen")
    monkeypatch.setattr(worker, "run", lambda db: called.append("resume"))
    monkeypatch.setattr(worker, "publish", lambda *args: called.append("finalize"))
    startup.resume()
    assert not path.exists()
    db = sqlite3.connect(path)
    _, finish = trial.register(db, "frozen", 801)
    db.close()
    monkeypatch.setattr(startup.time, "time", lambda: 902.0)
    stop.touch()
    startup.resume()
    assert stop.exists() and not called
    stop.unlink()
    head.write_text("ref: refs/heads/other")
    startup.resume()
    assert not called
    head.write_text("ref: refs/heads/codex/wintrader-studio")
    monkeypatch.setattr(worker, "version", lambda: "changed")
    with pytest.raises(ValueError, match="frozen"):
        startup.resume()
    monkeypatch.setattr(worker, "version", lambda: "frozen")
    startup.resume()
    assert called == ["resume"]
    monkeypatch.setattr(startup.time, "time", lambda: finish + 1.0)
    startup.resume()
    assert called == ["resume", "finalize"]


def test_forward_parity_with_desktop_replay(scripts):
    """Optional local cache test, never loads the locked data or the trial DB."""
    _, models, _ = scripts
    cache = Path("reports/focus15/2026.parquet")
    paths = {pair: Path(f"reports/magnitude/{pair}-1m.parquet") for pair in PAIRS}
    if not cache.exists() or not all(p.exists() for p in paths.values()):
        pytest.skip("Desktop replay caches unavailable")
    sample = pd.read_parquet(cache)
    target = sample.index.max()
    assert target < pd.Timestamp("2026-02-14", tz="UTC")
    minute = {p: pd.read_parquet(path).loc[:target].tail(36 * 1440) for p, path in paths.items()}
    results = models.Models().predict(minute, int(target.timestamp()))
    for i, pair in enumerate(PAIRS):
        old = sample.loc[sample.coin == i].loc[target]
        _, rows = results[pair]
        assert set(rows) == set(models.NAMES)
        for name in ["focus", "boost", "surge", "blend", "studio", "moves", "regime"]:
            assert rows[name][0] == pytest.approx(old[name], abs=1e-7)
        for name, col in [
            ("focus", "per_coin"),
            ("surge", "standard"),
            ("focus_watch", "per_coin_wide"),
            ("blend_watch", "expanded"),
        ]:
            assert rows[name][1] == old[col]
