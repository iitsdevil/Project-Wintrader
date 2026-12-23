"""Operations: run status, watchdog, heartbeat, missed forecasts, backup and restore."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_inputs
from wintrader import backup, ops, scheduler
from wintrader.config import load_config
from wintrader.monitor import alerts
from wintrader.monitor.live import read_predictions
from wintrader.serve import service
from wintrader.store import ParquetStore

T0 = pd.Timestamp("2026-12-01 10:00", tz="UTC")
SYMBOL = "RND/USDT"


@pytest.fixture()
def c(cfg, tmp_path):
    """A config whose state files live in this test's own folder."""
    return cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"symbols": [SYMBOL], "data_dir": tmp_path / "data"}),
        "ops": cfg.ops.model_copy(update={
            "status": tmp_path / "status.json",
            "backup": cfg.ops.backup.model_copy(update={
                "dir": tmp_path / "backups", "keep": 2,
                "include": ["data", "results", "mlflow.db", "not_there"]})}),
        "monitoring": cfg.monitoring.model_copy(update={
            "alerts": cfg.monitoring.alerts.model_copy(update={"state": tmp_path / "al.json"})}),
    })


@pytest.fixture()
def sent(monkeypatch):
    """Alert texts that would have been delivered."""
    out: list[str] = []
    monkeypatch.setattr(alerts, "_deliver", lambda text, timeout: out.append(text) or [])
    return out


# ------------------------------------------------------------------------- run status


def test_status_keeps_the_last_success_and_the_last_failure(c):
    assert ops.read_status(c) == {}
    ops.record(c, "cycle", True, {"new_predictions": 3}, now=T0)
    ops.record(c, "cycle", False, error="boom", now=T0 + pd.Timedelta(hours=1))
    entry = ops.read_status(c)["cycle"]
    assert entry["last_success"].startswith("2026-12-01T10:00")
    assert entry["last_failure"].startswith("2026-12-01T11:00")
    assert entry["last_error"] == "boom" and entry["detail"] == {"new_predictions": 3}
    assert not c.ops.status.with_suffix(".tmp").exists()


def test_watchdog_reports_a_late_cycle_a_full_disk_and_a_dead_database(c, sent, monkeypatch):
    monkeypatch.setattr(ops, "registry_error", lambda cfg: None)
    monkeypatch.setattr(ops, "disk_used_pct", lambda path: 40.0)
    just_started = T0 - pd.Timedelta(minutes=5)
    assert ops.watchdog(c, T0, started=just_started) == {}  # no cycle yet, but too early to say
    assert "never completed" in ops.watchdog(c, T0)["watchdog/cycle"]

    ops.record(c, ops.CYCLE, True, now=T0)
    assert ops.watchdog(c, T0 + pd.Timedelta(minutes=70)) == {}
    late = ops.watchdog(c, T0 + pd.Timedelta(minutes=80))
    assert "no successful cycle for 80 minutes" in late["watchdog/cycle"]

    monkeypatch.setattr(ops, "disk_used_pct", lambda path: 99.0)
    monkeypatch.setattr(ops, "registry_error", lambda cfg: "OperationalError: no route")
    problems = ops.watchdog(c, T0 + pd.Timedelta(minutes=81))
    assert set(problems) == {"watchdog/cycle", "watchdog/disk", "watchdog/database"}
    assert "99% full" in problems["watchdog/disk"]
    # each condition was alerted once; the repeats fell inside the cooldown
    assert sum("never completed" in t or "no successful cycle" in t for t in sent) == 1
    assert sum("99% full" in t for t in sent) == 1 and sum("unreachable" in t for t in sent) == 1


def test_real_disk_and_registry_checks_work_without_mocks(c):
    assert 0 < ops.disk_used_pct(c.data.data_dir) < 100  # the folder does not exist yet
    broken = c.model_copy(update={"tracking": c.tracking.model_copy(update={
        "uri": "postgresql://nobody:x@127.0.0.1:1/none"})})
    assert ops.registry_error(broken)


def test_ping_only_when_configured_and_never_logs_the_url(c, monkeypatch, caplog):
    monkeypatch.delenv(ops.PING_ENV, raising=False)
    assert ops.ping(c) is False
    calls = []

    class Ok:
        def raise_for_status(self):
            return None

    monkeypatch.setenv(ops.PING_ENV, "https://hc.invalid/ping/SECRET-UUID")
    monkeypatch.setattr(ops.requests, "get", lambda url, timeout: calls.append(url) or Ok())
    assert ops.ping(c) and calls == ["https://hc.invalid/ping/SECRET-UUID"]

    def down(url, timeout):
        raise ops.requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(ops.requests, "get", down)
    assert ops.ping(c) is False and "SECRET" not in caplog.text


# -------------------------------------------------------------------- missed forecasts


def test_missed_bars_follow_each_horizons_own_grid():
    last = pd.Timestamp("2026-12-01 03:00", tz="UTC")  # bar that closed at 04:00
    now_bar = pd.Timestamp("2026-12-01 13:00", tz="UTC")
    hourly = service.missed_bars(last, now_bar, "1h", "1h")
    assert len(hourly) == 9 and hourly[0] == last + pd.Timedelta(hours=1)
    assert hourly[-1] == now_bar - pd.Timedelta(hours=1)
    four = service.missed_bars(last, now_bar, "4h", "1h")  # closes at 08:00 and 12:00
    assert list(four) == [pd.Timestamp("2026-12-01 07:00", tz="UTC"),
                          pd.Timestamp("2026-12-01 11:00", tz="UTC")]
    assert len(service.missed_bars(last, last + pd.Timedelta(hours=1), "1h", "1h")) == 0


class _Bundle:
    base_p_up, version, approved, features = 0.5, 1, True, ["f"]

    class model:
        @staticmethod
        def used_input_mask():
            return [True]

    def predict(self, x):
        return pd.DataFrame({"p_up": 0.55, "q10": -0.01, "q50": 0.0, "q90": 0.01, "vol": 0.01},
                            index=x.index)

    def contributions(self, x, top):
        return []


def test_downtime_is_logged_as_missed_and_never_forecast_afterwards(c, sent, monkeypatch):
    """The system forecasts at bar k, is down for 9 bars, and comes back."""
    full = make_inputs(600)
    x = pd.DataFrame({"f": np.arange(600.0)}, index=full.ohlcv.index)
    k = 590
    state = {"n": k}

    from wintrader.features.registry import FeatureRegistry, FeatureSpec

    specs = FeatureRegistry()
    specs.register(FeatureSpec("f", "synthetic", "1h", 1, "ohlcv"))

    def latest(cfg, store, symbol):
        return x.iloc[:state["n"]], full.truncated(state["n"]), specs

    monkeypatch.setattr(service, "_feature_snapshot", latest)
    monkeypatch.setattr(service, "forecast_time",
                        lambda: x.index[state["n"] - 1] + pd.Timedelta(hours=1))
    monkeypatch.setattr(service.registry, "load",
                        lambda cfg, s, h, role: _Bundle() if role == "champion" else None)
    monkeypatch.setattr(ops, "ping", lambda cfg: False)
    one = c.model_copy(update={"production": c.production.model_copy(update={"horizons": ["1h"]})})
    store = ParquetStore(one.data.data_dir)

    first = scheduler.run_cycle(one, store, ingest=False)
    assert [(p["logged"], p["missed"]) for p in first] == [(True, 0)]
    state["n"] = 600  # ten bars later
    back = scheduler.run_cycle(one, store, ingest=False)
    assert [(p["logged"], p["missed"]) for p in back] == [(True, 9)]

    log = read_predictions(store, SYMBOL, "1h", "champion")
    assert list(log.index) == [x.index[k - 1], x.index[599]]  # nothing filled in between
    missed = store.read(ops.missed_dataset(SYMBOL, "1h", "champion"))
    assert list(missed.index) == list(x.index[k:599])
    assert (missed["available_time"] == missed.index + pd.Timedelta(hours=1)).all()
    assert ops.count_missed(one, store) == 9
    assert scheduler.run_cycle(one, store, ingest=False)[0]["missed"] == 0  # counted once
    assert any("9 forecast bar(s) were missed" in t for t in sent)
    status = ops.read_status(one)
    assert status[ops.CYCLE]["last_success"] and status[ops.FORECAST]["detail"]["missed"] == 0
    assert status[ops.FORECAST]["detail"]["outcomes_recorded"] == 0  # no bars in this store
    assert len(set(log["inputs_hash"])) == 2 and log["inputs_hash"].str.len().eq(16).all()
    s = ops.summary(one, store)
    assert s["missed_forecasts_total"] == 9 and s["scheduler_ok"]
    assert s["last_forecast"] == {"RND-USDT/1h": (x.index[599] + pd.Timedelta(hours=1)).isoformat()}


def test_a_failed_forecast_is_recorded_alerted_and_not_pinged(c, sent, monkeypatch):
    def broken(cfg, store, symbol):
        raise RuntimeError("model file unreadable")

    pings = []
    monkeypatch.setattr(service, "predict_symbol", broken)
    monkeypatch.setattr(ops, "ping", lambda cfg: pings.append(1))
    assert scheduler.run_cycle(c, ParquetStore(c.data.data_dir), ingest=False) == []
    status = ops.read_status(c)
    assert "model file unreadable" in status[ops.FORECAST]["last_error"]
    assert "last_success" not in status[ops.CYCLE] and status[ops.CYCLE]["last_failure"]
    assert pings == [] and any("forecast job failed" in t for t in sent)


def test_a_failed_feed_is_alerted_but_the_cycle_still_counts(c, sent, monkeypatch):
    from wintrader.ingest.runner import JobResult

    monkeypatch.setattr(scheduler, "build_jobs", lambda cfg: [])
    monkeypatch.setattr(scheduler, "run_jobs", lambda jobs, store: [
        JobResult("ohlcv/x/A/1h", fetched=5, added=5), JobResult("series/x/A/oi", error="timeout")])
    monkeypatch.setattr(service, "predict_symbol", lambda cfg, store, symbol: [])
    monkeypatch.setattr(ops, "ping", lambda cfg: True)
    scheduler.run_cycle(c, ParquetStore(c.data.data_dir))
    status = ops.read_status(c)
    assert "series/x/A/oi" in status[ops.INGEST]["last_error"]
    assert status[ops.CYCLE]["detail"]["ingest_failed"] == ["series/x/A/oi"]
    assert any("ingest failed for 1 feed(s)" in t for t in sent)


# --------------------------------------------------------------------------- heartbeat


def test_heartbeat_is_sent_once_a_day_with_the_key_facts(c, sent, monkeypatch):
    monkeypatch.setattr(ops, "registry_error", lambda cfg: "down")
    ops.record(c, ops.CYCLE, True, now=T0)
    ops.record(c, "backup", True, now=T0 - pd.Timedelta(hours=8))
    ops.record(c, "backup", False, error="disk full", now=T0 - pd.Timedelta(hours=1))
    store = ParquetStore(c.data.data_dir)
    lines = ops.heartbeat(c, store, T0 + pd.Timedelta(minutes=10))
    text = "\n".join(lines)
    assert lines[0] == "scheduler OK" and "registry unreachable" in text
    assert "missed forecasts: 0 in 24h, 0 in total" in text and "disk " in text
    assert "last backup: 2026-12-01T02:00 (FAILED 2026-12-01T09:00)" in text
    assert "last retrain: never" in text
    ops.heartbeat(c, store, T0 + pd.Timedelta(hours=2))  # same day: not sent twice
    late = ops.heartbeat(c, store, T0 + pd.Timedelta(days=1))
    assert late[0].startswith("SCHEDULER LATE")
    assert [t.splitlines()[0] for t in sent] == ["[wintrader] daily status"] * 2


# ------------------------------------------------------------------ backup and restore


def _state(root):
    (root / "data" / "ohlcv").mkdir(parents=True)
    (root / "data" / "ohlcv" / "bars.parquet").write_bytes(b"PAR1" + bytes(range(256)) * 50)
    (root / "results").mkdir()
    (root / "results" / "holdout_access.log").write_text("2026-11-16\tfit\n", encoding="utf-8")
    db = sqlite3.connect(root / "mlflow.db")
    db.execute("create table models (name text, version int)")
    db.execute("insert into models values ('wintrader-BTC-USDT-1h', 3)")
    db.commit()
    return db  # left open on purpose: the backup must cope with a database in use


def test_backup_restores_byte_for_byte_into_an_empty_folder(c, tmp_path):
    root, target = tmp_path / "live", tmp_path / "restored"
    root.mkdir()
    db = _state(root)
    with sqlite3.connect(root / "data/pulse.sqlite") as ledger:
        ledger.execute("PRAGMA journal_mode=WAL")
        ledger.execute("CREATE TABLE calls(n INTEGER)")
        ledger.execute("INSERT INTO calls VALUES(42)")
        ledger.commit()
        archive = backup.create_backup(c, T0, root=root)
    ledger.close()
    db.close()
    assert archive.name == "wintrader-20261201T100000Z.tar.gz"
    assert archive.with_suffix(".sha256").exists() and not list(archive.parent.glob("*.partial"))

    assert backup.restore(archive, target) == ["data", "mlflow.db", "results"]
    for rel in ("data/ohlcv/bars.parquet", "results/holdout_access.log"):
        assert (target / rel).read_bytes() == (root / rel).read_bytes()
    with sqlite3.connect(target / "data/pulse.sqlite") as ledger:
        assert ledger.execute("SELECT n FROM calls").fetchone() == (42,)
    ledger.close()
    restored = sqlite3.connect(target / "mlflow.db")
    assert restored.execute("select name, version from models").fetchall() == [
        ("wintrader-BTC-USDT-1h", 3)]
    restored.close()


def test_backup_holds_the_code_and_git_history_but_no_secrets(c, tmp_path):
    root, target = tmp_path / "live", tmp_path / "restored"
    for name in (".git/HEAD", "src/wintrader/a.py", "src/wintrader/__pycache__/a.pyc", ".env",
                 "15m Forward Test.cmd"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name, encoding="utf-8")
    shipped = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml").ops.backup
    assert {".git", "src", "scripts", "tests", "configs"} <= {str(p) for p in shipped.include}
    assert ".env" not in {str(p) for p in shipped.include}
    c = c.model_copy(update={"ops": c.ops.model_copy(update={"backup": c.ops.backup.model_copy(
        update={"include": shipped.include})})})
    backup.restore(backup.create_backup(c, T0, root=root), target)
    kept = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    assert kept == {".git/HEAD", "src/wintrader/a.py", "15m Forward Test.cmd"}


def test_restore_refuses_damage_and_overwrites_and_old_archives_are_pruned(c, tmp_path):
    root = tmp_path / "live"
    root.mkdir()
    _state(root).close()
    archives = [backup.create_backup(c, T0 + pd.Timedelta(days=d), root=root) for d in range(3)]
    assert [a.exists() for a in archives] == [False, True, True]  # keep = 2
    assert not archives[0].with_suffix(".sha256").exists()
    assert backup.latest_backup(c, root) == archives[2]

    with pytest.raises(FileExistsError, match="already exist"):
        backup.restore(archives[2], root)  # the live folder is not empty
    (root / "results" / "holdout_access.log").write_text("changed", encoding="utf-8")
    backup.restore(archives[2], root, force=True)
    assert "fit" in (root / "results" / "holdout_access.log").read_text(encoding="utf-8")

    damaged = archives[1]
    damaged.write_bytes(damaged.read_bytes()[:-20] + b"x" * 20)
    with pytest.raises(ValueError, match="checksum"):
        backup.restore(damaged, tmp_path / "elsewhere")
    assert not (tmp_path / "elsewhere").exists()
    archives[2].with_suffix(".sha256").unlink()
    with pytest.raises(FileNotFoundError, match="checksum"):
        backup.restore(archives[2], tmp_path / "elsewhere")
