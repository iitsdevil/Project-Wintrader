"""Scheduled jobs (APScheduler, UTC).

    cycle     at every base-bar close: ingest new data, compute features, log
              predictions for each horizon whose own bar just closed
    monitor   daily: feed staleness, drift, live vs backtest, rollback, alerts
    retrain   weekly: walk-forward validation, gates, register, promote

Each job catches its own errors and raises an alert, so one failure never stops the
scheduler. Jobs never overlap with themselves (``max_instances=1``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd

from wintrader import training
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.ingest import build_jobs, run_jobs
from wintrader.monitor import alerts
from wintrader.monitor import run as monitor_run
from wintrader.serve import service
from wintrader.store import ParquetStore
from wintrader.store.base import Store

log = logging.getLogger(__name__)


def run_cycle(cfg: AppConfig, store: Store, ingest: bool = True) -> list[dict[str, Any]]:
    """One bar-close cycle. A feed that fails is reported by the ingest runner and does
    not stop the predictions; a bar that never arrived simply yields no new forecast."""
    if ingest:
        failed = [r.dataset for r in run_jobs(build_jobs(cfg), store) if r.error]
        if failed:
            log.warning("ingest failed for: %s", ", ".join(failed))
    out: list[dict[str, Any]] = []
    for symbol in cfg.data.symbols:
        try:
            out += service.predict_symbol(cfg, store, symbol)
        except FileNotFoundError as exc:
            log.error("%s: %s", symbol, exc)
    new = [p for p in out if p["logged"]]
    log.info("cycle: %d new predictions logged (%d computed)", len(new), len(out))
    return out


def _guarded(name: str, cfg: AppConfig, fn: Callable[[], Any]) -> Callable[[], None]:
    def job() -> None:
        try:
            fn()
        except Exception as exc:
            log.exception("scheduled job %s failed", name)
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
    return sched
