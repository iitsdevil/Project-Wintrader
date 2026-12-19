"""Scheduled jobs (APScheduler, UTC).

    cycle     at every base-bar close: ingest new data, compute features, log
              predictions for each horizon whose own bar just closed
    monitor   daily: feed staleness, drift, live vs backtest, rollback, alerts
    retrain   weekly: walk-forward validation, gates, register, promote
    heartbeat daily: one status message
    live_report weekly: live forecasts against the backtest, saved and sent
    news      every 10 minutes: new headlines from the RSS feeds (shown on the site)
    backup    nightly: archive of the file-based state
    watchdog  every few minutes: late cycle, full disk, unreachable database

After downtime the first cycle back-fills the DATA (ingest is incremental from the last
stored row). It never back-fills FORECASTS: bars that passed are logged as missed.

Each job catches its own errors and raises an alert, so one failure never stops the
scheduler. Jobs never overlap with themselves (``max_instances=1``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd

from wintrader import backup, ledger, news, ops, training
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.ingest import build_jobs, run_jobs
from wintrader.monitor import alerts, live_report
from wintrader.monitor import run as monitor_run
from wintrader.serve import service
from wintrader.store import ParquetStore
from wintrader.store.base import Store

log = logging.getLogger(__name__)


def run_cycle(cfg: AppConfig, store: Store, ingest: bool = True) -> list[dict[str, Any]]:
    """One bar-close cycle. A feed that fails is reported by the ingest runner and does
    not stop the predictions; a bar that never arrived simply yields no new forecast."""
    a = cfg.monitoring.alerts
    failed: list[str] = []
    if ingest:
        # Incremental from the last stored row of every feed, so after downtime this
        # also back-fills everything the exchange still serves.
        results = run_jobs(build_jobs(cfg), store)
        failed = [r.dataset for r in results if r.error]
        ops.record(cfg, ops.INGEST, not failed,
                   {"feeds": len(results), "rows_added": sum(r.added for r in results)},
                   error="failed: " + ", ".join(failed))
        if failed:
            log.warning("ingest failed for: %s", ", ".join(failed))
            alerts.send(a, "ingest", f"ingest failed for {len(failed)} feed(s)", failed)
    out: list[dict[str, Any]] = []
    errors: list[str] = []
    for symbol in cfg.data.symbols:
        try:
            out += service.predict_symbol(cfg, store, symbol)
        except Exception as exc:  # noqa: BLE001 - one asset must not stop the others
            log.exception("%s: forecast failed", symbol)
            errors.append(f"{symbol}: {type(exc).__name__}: {str(exc)[:200]}")
    new = [p for p in out if p["logged"]]
    missed = sum(p["missed"] for p in out)
    outcomes = 0
    try:
        outcomes = ledger.record_all(cfg, store)  # forecasts whose horizon has passed
    except Exception as exc:  # noqa: BLE001 - retried next cycle; forecasts are safe
        log.exception("recording outcomes failed")
        errors.append(f"outcomes: {type(exc).__name__}: {str(exc)[:200]}")
    detail = {"new_predictions": len(new), "computed": len(out), "missed": missed,
              "outcomes_recorded": outcomes}
    ops.record(cfg, ops.FORECAST, not errors, detail, error="; ".join(errors))
    if errors:
        alerts.send(a, "forecast", "forecast job failed", errors)
    if missed:
        alerts.send(a, "missed", f"{missed} forecast bar(s) were missed while not running",
                    ["they are logged as missing and will not be filled in"])
    log.info("cycle: %d new predictions logged (%d computed, %d missed)", len(new), len(out),
             missed)
    if not errors:
        ops.record(cfg, ops.CYCLE, True, {**detail, "ingest_failed": failed})
        ops.ping(cfg)
    else:
        ops.record(cfg, ops.CYCLE, False, detail, error="; ".join(errors))
    return out


def _guarded(name: str, cfg: AppConfig, fn: Callable[[], Any]) -> Callable[[], None]:
    def job() -> None:
        try:
            fn()
            if name not in (ops.CYCLE, "watchdog"):  # the cycle records itself
                ops.record(cfg, name, True)
        except Exception as exc:
            log.exception("scheduled job %s failed", name)
            ops.record(cfg, name, False, error=f"{type(exc).__name__}: {exc}")
            alerts.send(cfg.monitoring.alerts, f"job/{name}", f"scheduled job '{name}' failed",
                        [f"{type(exc).__name__}: {exc}"[:300]])

    job.__name__ = name
    return job


def _bar_trigger(cfg: AppConfig) -> dict[str, Any]:
    """Cron fields that fire shortly after every base-timeframe bar closes."""
    minutes = int(timeframe_to_timedelta(cfg.data.base_timeframe) / pd.Timedelta(minutes=1))
    second = cfg.scheduler.bar_close_delay_s
    if minutes < 60:
        return {"minute": f"*/{minutes}", "second": second}
    if minutes % 60 or minutes > 1440 or 24 % (minutes // 60):
        raise ValueError(f"unsupported base timeframe for scheduling: {cfg.data.base_timeframe}")
    return {"hour": f"*/{minutes // 60}", "minute": 0, "second": second}


def build_scheduler(cfg: AppConfig, store: Store | None = None, blocking: bool = True):
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    store = store if store is not None else ParquetStore(cfg.data.data_dir)
    sched = (BlockingScheduler if blocking else BackgroundScheduler)(timezone="UTC")
    common = {"max_instances": 1, "coalesce": True,
              "misfire_grace_time": cfg.scheduler.misfire_grace_s}
    sched.add_job(_guarded("cycle", cfg, lambda: run_cycle(cfg, store)),
                  CronTrigger(timezone="UTC", **_bar_trigger(cfg)), id="cycle", **common)
    sched.add_job(_guarded("monitor", cfg, lambda: monitor_run.run(cfg, store)),
                  CronTrigger.from_crontab(cfg.scheduler.monitor_cron, timezone="UTC"),
                  id="monitor", **common)
    sched.add_job(_guarded("retrain", cfg, lambda: training.retrain(cfg, store)),
                  CronTrigger.from_crontab(cfg.scheduler.retrain_cron, timezone="UTC"),
                  id="retrain", **common)
    sched.add_job(_guarded("heartbeat", cfg, lambda: ops.heartbeat(cfg, store)),
                  CronTrigger.from_crontab(cfg.scheduler.heartbeat_cron, timezone="UTC"),
                  id="heartbeat", **common)
    sched.add_job(_guarded("news", cfg, lambda: news.collect(cfg)),
                  IntervalTrigger(minutes=cfg.news.collect_minutes, timezone="UTC"),
                  id="news", **common)
    sched.add_job(_guarded("live_report", cfg, lambda: live_report.run(cfg, store)),
                  CronTrigger.from_crontab(cfg.scheduler.live_report_cron, timezone="UTC"),
                  id="live_report", **common)
    sched.add_job(_guarded("backup", cfg, lambda: backup.create_backup(cfg)),
                  CronTrigger.from_crontab(cfg.scheduler.backup_cron, timezone="UTC"),
                  id="backup", **common)
    started = pd.Timestamp.now(tz="UTC")
    sched.add_job(_guarded("watchdog", cfg, lambda: ops.watchdog(cfg, started=started)),
                  IntervalTrigger(minutes=cfg.scheduler.watchdog_minutes, timezone="UTC"),
                  id="watchdog", **common)
    return sched
