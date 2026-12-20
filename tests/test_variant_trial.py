"""Desktop regression tests. Never persist mock forecasts in any registered trial."""

import csv
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import variant_trial

    return variant_trial


def test_archived_calls_match_offline_replay(trial, tmp_path):
    import focus15_variants as w
    import variant_report as report
    from checkpoint_data import CACHE, START, STOP

    if not all(
        p.exists()
        for p in (
            w.sync.DB,
            w.sync.SOURCE,
            CACHE / "BTCUSDT-recorded.parquet",
            CACHE / "BTCUSDT-recorded-minutes.parquet",
        )
    ):
        pytest.skip("Desktop reference ledger and cached bars required")
    db = sqlite3.connect(":memory:", uri=True)
    w.attach(db)
    feed = w.Feed()
    start, _ = trial.register(
        db, w.version(), w.sync.version(), w.sync.fingerprint(), lambda: START - 1
    )
    assert start == START
    minutes = {p: pd.read_parquet(CACHE / f"{p}-recorded-minutes.parquet") for p in trial.PAIRS}
    seconds = {p: pd.read_parquet(CACHE / f"{p}-recorded.parquet") for p in trial.PAIRS}

    def ts(t):
        return pd.Timestamp(t, unit="s", tz="UTC")

    for t in range(START, STOP, 900):
        for delay in trial.TIMES:
            signals = None
            if delay not in (0, 60):
                end = t if delay < 60 else t + delay
                m = {p: x.loc[ts(t - 3600) : ts(end)] for p, x in minutes.items()}
                s = {p: x.loc[ts(t + 1) : ts(t + delay)] for p, x in seconds.items()}
                signals = trial.observe(t, delay, trial.prices(db, t), m, s, feed.trees)
            assert trial.record(
                db, t, delay, feed.levels, signals, clock=lambda t=t, d=delay: t + d + 10
            )
    rows = report.rows(db)
    assert len(rows) == 120
    with Path("results/checkpoints/recorded_calls.csv").open(newline="") as f:
        expected = {
            (int(pd.Timestamp(r["start_utc"]).timestamp()), r["pair"]): r for r in csv.DictReader(f)
        }
    for r in rows:
        assert r["mask"] == 63
        ref = expected[r["origin"], r["pair"]]
        for name in trial.REFS + trial.MODELS:
            assert (r[name] if r[name] is not None else -1) == int(ref[name])
    assert not report.publish(db, tmp_path, STOP + 3, "")
    info = json.loads((tmp_path / "daily/2026-12-20.json").read_text())
    assert info["settled"] == 120 and info["events"] == 17 and len(info["metrics"]) == 28
    assert info["missed_checks"] == 0
    assert "Unanimous alert" in (tmp_path / "daily/index.html").read_text(encoding="utf8")
    import shadow_daily

    previous = "<section>Previous cohorts</section>"
    merged = shadow_daily.include_variants(previous, tmp_path / "daily", "2026-12-20")
    assert "Seven-model CSV" in merged and 'id="seven"' in merged and 'id="timing"' in merged
    assert previous in merged
    assert previous == shadow_daily.include_variants(previous, tmp_path / "daily", "2026-12-19")
    db.close()


def sample(trial):
    db = sqlite3.connect(":memory:")
    db.executescript("""
      ATTACH ':memory:' AS synced;
      ATTACH ':memory:' AS shadow;
      CREATE TABLE synced.registration(start,finish,version);
      INSERT INTO synced.registration VALUES(900,90000,'sync');
      CREATE TABLE shadow.trial(finish,version);
      INSERT INTO shadow.trial VALUES(90000,'four');
      CREATE TABLE synced.initial(origin,pair,price,standard,score,level,alert,issued);
      CREATE TABLE synced.recheck(origin,pair,change,excursion,joint,alert,issued);
      CREATE TABLE shadow.issued(origin,pair,model,price,alert,issued);
      CREATE TABLE shadow.outcomes(origin,pair,received,price,event);
    """)
    assert trial.register(db, "test", "sync", "four", lambda: 890) == (900, 90000)
    for t in (900, 1800, 2700, 85500):
        for p in trial.PAIRS:
            db.execute(
                "INSERT INTO synced.initial VALUES(?,?,100,0,.1,.5,?,?)",
                (t, p, int(t != 2700), t + 4),
            )
            for model in ("focus_watch", "pressure_watch", "range_watch"):
                db.execute(
                    "INSERT INTO shadow.issued VALUES(?,?,?,100,?,?)",
                    (t, p, model, int(t != 2700), t + 3),
                )
    db.commit()
    return db, {p: 0.5 for p in trial.PAIRS}


def test_unanimity_delayed_credits_and_early_warning(trial):
    import variant_report as report

    db, limits = sample(trial)
    assert trial.record(db, 900, 0, limits, clock=lambda: 905)
    for p in trial.PAIRS:
        db.execute("INSERT INTO shadow.outcomes VALUES (900,?,1806,100,0)", (p,))
    assert not any(sum(b) for b in trial.credits(db, 1800).values())
    for p in trial.PAIRS:
        assert trial.credits(db, 2700)[p, "adaptive_fast"] == (1, 1, 1, 1)
        assert trial.credits(db, 2700)[p, "adaptive_shared"] == (0, 0, 0, 0)
    assert trial.record(db, 2700, 0, limits, clock=lambda: 2706)
    signals = {p: trial.Signal(0.002, 0.002, 0.002, True) for p in trial.PAIRS}
    signals[trial.PAIRS[0]] = trial.Signal(0.002, 0.002, 0.005, True)
    for delay in (15, 30):
        assert trial.record(db, 2700, delay, limits, signals, lambda delay=delay: 2701 + delay)
    assert trial.credits(db, 3600)[trial.PAIRS[1], "adaptive_fast"] == (0, 0, 0, 0)
    assert trial.credits(db, 4500)[trial.PAIRS[1], "adaptive_fast"] == (0, 0, 0, 0)
    assert not trial.record(db, 2700, 15, limits, signals, lambda: 2719)
    log = report.warning_rows(report.rows(db))
    assert len(log) == 2 and all(r["lead"] == 884 and r["seconds"] == 15 for r in log)
    db.close()


def test_deadlines_registration_and_reporting(trial, tmp_path):
    import variant_report as report

    db, limits = sample(trial)
    with pytest.raises(ValueError):
        trial.register(db, "other", "sync", "four")
    with pytest.raises(ValueError):
        trial.record(db, 0, 0, limits)
    assert not trial.record(db, 900, 0, limits, clock=iter([909, 911]).__next__)
    assert not report.rows(db)
    assert trial.record(db, 85500, 0, limits, clock=lambda: 85506)
    assert not trial.record(db, 85500, 15, limits, {}, lambda: 85519)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM calls")
    report.publish(db, tmp_path, 86401, "")
    yesterday = tmp_path / "daily/1970-01-01.json"
    info = json.loads(yesterday.read_text())
    assert info["pending"] == 3 and info["settled"] == 0 and info["missed_checks"] == 15
    for p in trial.PAIRS:
        db.execute("INSERT INTO shadow.outcomes VALUES (85500,?,86404,101,1)", (p,))
    report.publish(db, tmp_path, 86407, "")
    info = json.loads(yesterday.read_text())
    assert info["events"] == 3 and info["metrics"][4]["caught"] == 0
    assert next(r for r in info["metrics"] if r["model"] == "adaptive_shared")["caught"] == 3
    assert "1970-01-02" in (tmp_path / "daily/index.html").read_text(encoding="utf8")
    db.close()


def test_resume_only_when_all_three_workers_enabled(trial, tmp_path, monkeypatch):
    import focus15_resume as resume

    commands = []
    monkeypatch.setattr(resume.subprocess, "Popen", lambda cmd, cwd: commands.append(cmd))
    monkeypatch.setattr(resume.time, "time", lambda: 905.0)
    resume.resume_variants(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    source, _ = sample(trial)
    for name, schema in (("shadow", "shadow"), ("sync", "synced"), ("variants", "main")):
        copy = sqlite3.connect(data / f"focus15-{name}.sqlite")
        source.backup(copy, name=schema)
        copy.close()
        stop = tmp_path / "reports" / f"focus15-{name}" / "stop"
        stop.parent.mkdir(parents=True)
        stop.touch()
        resume.resume_variants(tmp_path)
        stop.unlink()
    assert not commands
    resume.resume_variants(tmp_path)
    assert len(commands) == 1 and commands[0][-2:] == ["scripts/focus15_variants.py", "resume"]
    monkeypatch.setattr(resume.time, "time", lambda: 90001.0)
    resume.resume_variants(tmp_path)
    assert len(commands) == 1
    source.close()


def test_sync_warning_cannot_pay_for_earlier_alert(trial):
    db, limits = sample(trial)
    db.execute("UPDATE synced.initial SET alert=0,score=.9 WHERE origin=900")
    for p in trial.PAIRS:
        db.execute("INSERT INTO synced.recheck VALUES(900,?,.002,.002,1,1,965)", (p,))
    assert trial.record(db, 900, 0, limits, clock=lambda: 907)
    assert db.execute("SELECT sum(alert),sum(proposed) FROM calls").fetchone() == (0, 9)
    signals = {p: trial.Signal(0.002, 0.002, 0.002, True) for p in trial.PAIRS}
    assert trial.record(db, 900, 15, limits, signals, lambda: 916)
    assert db.execute("SELECT sum(alert) FROM calls").fetchone()[0] == 0
    assert trial.record(db, 900, 60, limits, clock=lambda: 966)
    assert db.execute("SELECT sum(alert) FROM calls").fetchone()[0] == 9
    db.close()
