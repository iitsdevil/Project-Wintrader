"""The watcher: today's kind of outage is noticed, restarted once and reported."""

import json
import os
import sqlite3
import threading

import pytest

from wintrader import keeper
from wintrader.monitor import alerts

NOW = 1_800_000_000.0


@pytest.fixture
def pc(cfg, tmp_path, monkeypatch):
    """A healthy PC: four live trials, a fresh recorder and plenty of memory."""
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "pulse.sqlite") as con:
        con.execute("CREATE TABLE ranges(horizon TEXT, issued REAL)")
        con.execute("INSERT INTO ranges VALUES('5m',?)", (NOW - 60,))
    con.close()
    for name in keeper.TRIALS:
        beat(tmp_path, name, NOW - 30)
    a = cfg.monitoring.alerts.model_copy(update={"state": tmp_path / "alerts.json"})
    c = cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"data_dir": data}),
        "monitoring": cfg.monitoring.model_copy(update={"alerts": a})})
    started, sent = [], []
    monkeypatch.setattr(keeper, "_last_restart", 0.0)
    monkeypatch.setattr(keeper, "current", [])
    monkeypatch.setattr(keeper, "free_memory_gb", lambda: 20.0)
    monkeypatch.setattr(keeper, "restart_trials", lambda: started.append(1) or True)
    monkeypatch.setattr(alerts, "_deliver", lambda text, timeout: sent.append(text) or [])
    return c, tmp_path, started, sent


def beat(root, name, when, status="Monitoring"):
    folder = root / "reports" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps({"status": status, "heartbeat": when}))


def test_a_healthy_pc_is_left_alone(pc):
    c, root, started, sent = pc
    assert keeper.check(c, root, NOW) == {} and not started and not sent


def test_a_crashed_trial_is_restarted_once_and_reported(pc):
    c, root, started, sent = pc
    beat(root, "focus15-shadow", NOW - 700)
    text = keeper.check(c, root, NOW)["watchdog/trials"]
    assert "1 of the 4" in text and "focus15-shadow" in text and "stay missed" in text
    assert "has not worked yet" in keeper.check(c, root, NOW + 300)["watchdog/trials"]
    assert len(started) == 1 and len(sent) == 1
    keeper.check(c, root, NOW + 2000)
    assert len(started) == 2


def test_stopped_or_finished_trials_are_not_restarted(pc):
    c, root, started, _ = pc
    beat(root, "focus15-forward", NOW - 9e5, "Complete")
    beat(root, "focus15-sync", NOW - 9e5)
    (root / "reports/focus15-sync/stop").touch()
    assert keeper.check(c, root, NOW) == {} and not started


def test_nothing_is_started_while_memory_is_short(pc, monkeypatch):
    c, root, started, _ = pc
    beat(root, "focus15-forward", NOW - 700)
    monkeypatch.setattr(keeper, "free_memory_gb", lambda: 2.0)
    found = keeper.check(c, root, NOW)
    assert set(found) == {"watchdog/memory", "watchdog/trials"} and not started
    assert "Not restarted" in found["watchdog/trials"]
    assert keeper.current == list(found.values())  # what the site shows
    monkeypatch.setattr(keeper, "free_memory_gb", lambda: 4.5)  # enough for one trial
    keeper.check(c, root, NOW)
    assert started
    beat(root, "focus15-forward", NOW)
    assert keeper.check(c, root, NOW) == {} and keeper.current == []


def test_a_silent_recorder_is_reported(pc):
    c, root, *_ = pc
    assert "watchdog/recorder" in keeper.check(c, root, NOW + 1000)


def test_env_file_gives_only_our_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("WINTRADER_TELEGRAM_CHAT_ID", "old")
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    (tmp_path / ".env").write_text('# x\nPOSTGRES_PASSWORD=p\nWINTRADER_TELEGRAM_CHAT_ID="12"\n')
    keeper.load_env(tmp_path)
    assert os.environ["WINTRADER_TELEGRAM_CHAT_ID"] == "12"
    assert "POSTGRES_PASSWORD" not in os.environ


def test_watcher_survives_an_error(cfg, tmp_path, monkeypatch):
    seen, stop = [], threading.Event()

    def broken(*_):
        seen.append(1)
        if len(seen) == 3:
            stop.set()
        raise RuntimeError

    monkeypatch.setattr(keeper, "check", broken)
    monkeypatch.setattr(keeper, "GRACE_S", 0)
    monkeypatch.setattr(keeper, "EVERY_S", 0)
    keeper.start(cfg, tmp_path, stop).join(timeout=5)
    assert len(seen) == 3


def test_model_drift_stays_in_the_log(pc, cfg):
    c, _, _, sent = pc
    quiet = c.monitoring.alerts.model_copy(update={"quiet": ["model/"]})
    assert alerts.send(quiet, "model/BTC", "drift", ["x"]) and not sent
    assert alerts.send(quiet, "watchdog/x", "stopped", ["x"]) and len(sent) == 1
