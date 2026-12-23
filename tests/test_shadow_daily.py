import csv
import sqlite3
from pathlib import Path

import pytest


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import focus15_shadow as worker
    import shadow_daily as daily
    from focus15_report import write

    db = sqlite3.connect(":memory:")
    t, _ = worker.register(db, "test", 86400 - 901)
    assert t == 85500
    pairs = worker.trial.PAIRS

    def issue(origin):
        predictions = {}
        for p in pairs:
            alert = (
                {"focus", "focus_watch", "range_watch"}
                if p == pairs[0]
                else {"pressure", "pressure_watch"}
            )
            predictions[p] = (
                100.0,
                {m: (0.6 if m in alert else 0.1, int(m in alert), 0.5) for m in daily.NAMES},
            )
        flags = {p: {"usable": p != pairs[2]} for p in pairs}
        assert worker.issue(db, origin, predictions, flags, lambda: origin + 2)

    def publish(now):
        daily.publish(db, tmp_path, now, write)

    yield db, worker, daily, issue, publish, tmp_path / "daily"
    db.close()


def test_midnight_and_event_details(study):
    db, worker, daily, issue, publish, out = study
    publish(85499)
    assert not out.exists()
    issue(85500)
    publish(85503)
    latest = out / "index.html"
    assert "In progress" in latest.read_text(encoding="utf8")
    publish(86401)
    yesterday = out / "1970-01-01.html"
    assert "Awaiting outcomes" in yesterday.read_text(encoding="utf8")
    issue(86400)
    worker.trial.settle(
        db, 86400, lambda pair, t: 99.5 if pair == "BTCUSDT" else 100.0, lambda: 86403
    )
    publish(86404)
    page = yesterday.read_text(encoding="utf8")
    for text in ("Closed", "23:45", "-0.500%", "Caught", "Watch only", "Missed"):
        assert text in page
    assert 'http-equiv="refresh"' not in page
    assert 'href="1970-01-01.html"' in latest.read_text(encoding="utf8")
    with yesterday.with_suffix(".csv").open(encoding="utf8", newline="") as handle:
        rows = {(r["pair"], r["model"]): r for r in csv.DictReader(handle)}
    assert len(rows) == 24
    assert rows["BTCUSDT", "focus"]["hits"] == "1"
    assert rows["BTCUSDT", "range"]["missed"] == "1"
    assert rows["BTCUSDT", "range_watch"]["hits"] == "1"
    assert rows["JUPUSDT", "pressure"]["pressure_fallback"] == "1"
    assert rows["all", "pressure"]["false_alerts"] == "2"
    assert rows["all", "pressure"]["accuracy"] == "0.0"
    assert rows["all", "pressure"]["pressure_usable"] == "2"
    day = daily.daily_data(db, 86404)[-1]
    for row in day["rows"]:
        assert row["accuracy"] is None
        assert row["pending"] == row["issued"] and row["settled"] == 0
        assert row["false_alerts"] == row["hits"] == row["missed"] == 0
    assert day["events"] == []


def test_missing_intervals_and_export_recovery(study):
    db, worker, daily, issue, publish, out = study
    assert daily.daily_data(db, 85509)[0]["rows"][0]["missing_slots"] == 0
    assert daily.daily_data(db, 85511)[0]["rows"][0]["missing_slots"] == 3

    def fail(*args):
        raise OSError("busy")

    daily.update(db, out.parent, 85511, fail)
    assert not (out / "generation.json").exists()
    publish(85512)
    assert (out / "index.html").exists()
    issue(86400)
    publish(86402)
    assert "1970-01-02 UTC" in (out / "index.html").read_text(encoding="utf8")
    assert db.execute("select count(*) from issued").fetchone()[0] == 18
