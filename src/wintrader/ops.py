"""Operations: what ran when, self-checks, the daily heartbeat and the dead-man ping.

``record`` is called by every scheduled job and writes ``ops.status`` (a small JSON
file). Everything else reads it:

* ``watchdog``   problems that need a human: no successful cycle for too long, a full
                 disk, an unreachable model registry / database
* ``heartbeat``  one short daily status message
* ``/health``    the same facts over HTTP

The watchdog runs in the scheduler AND in the API process. The two are separate
containers, so a dead scheduler is noticed by the API. If the whole machine dies,
nothing inside it can say so: that is what the external ping is for.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from wintrader.config import AppConfig
from wintrader.monitor import alerts
from wintrader.store.base import Store, dataset_id

log = logging.getLogger(__name__)
_lock = threading.Lock()
PING_ENV = "WINTRADER_HEALTHCHECK_URL"
CYCLE, INGEST, FORECAST = "cycle", "ingest", "forecast"


def read_status(cfg: AppConfig) -> dict[str, Any]:
    try:
        return json.loads(Path(cfg.ops.status).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def record(cfg: AppConfig, job: str, ok: bool, detail: dict[str, Any] | None = None,
           error: str | None = None, now: pd.Timestamp | None = None) -> None:
    """Note that ``job`` just succeeded or failed. The last success survives a failure
    (and the other way round), so both are always visible."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    path = Path(cfg.ops.status)
    with _lock:
        status = read_status(cfg)
        entry = status.setdefault(job, {})
        entry["last_success" if ok else "last_failure"] = now.isoformat(timespec="seconds")
        if ok:
            entry["detail"] = detail or {}
        else:
            entry["last_error"] = (error or "failed")[:500]
            entry["failure_detail"] = detail or {}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, path)  # readers never see a half-written file


def age_minutes(stamp: str | None, now: pd.Timestamp) -> float | None:
    return None if not stamp else (now - pd.Timestamp(stamp)).total_seconds() / 60


def disk_used_pct(path: Path) -> float:
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    usage = shutil.disk_usage(path)
    return 100 * usage.used / usage.total


def registry_error(cfg: AppConfig) -> str | None:
    """None if the model registry (and with it the database behind MLflow) answers."""
    try:
        from wintrader.registry import _client

        _client(cfg)[1].search_registered_models(max_results=1)
        return None
    except Exception as exc:  # noqa: BLE001 - any failure means "unreachable"
        return f"{type(exc).__name__}: {str(exc)[:200]}"


def watchdog(cfg: AppConfig, now: pd.Timestamp | None = None,
             started: pd.Timestamp | None = None) -> dict[str, str]:
    """Problems found right now, keyed by alert key; each is alerted (rate-limited).

    ``started``: when the calling process started. A cycle cannot be overdue before the
    process has been up for the allowed age, so a fresh install does not alert at once."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    o = cfg.ops
    problems: dict[str, str] = {}
    last = read_status(cfg).get(CYCLE, {}).get("last_success")
    age = age_minutes(last, now)
    grace_over = started is None or (now - started).total_seconds() / 60 > o.max_cycle_age_min
    if age is None and grace_over:
        problems["watchdog/cycle"] = "the scheduler has never completed a cycle"
    elif age is not None and age > o.max_cycle_age_min:
        problems["watchdog/cycle"] = (f"no successful cycle for {age:.0f} minutes "
                                      f"(limit {o.max_cycle_age_min:.0f}); last at {last}")
    used = disk_used_pct(cfg.data.data_dir)
    if used > o.disk_alert_pct:
        problems["watchdog/disk"] = f"disk {used:.0f}% full (limit {o.disk_alert_pct:.0f}%)"
    err = registry_error(cfg)
    if err:
        problems["watchdog/database"] = f"model registry / database unreachable: {err}"
    for key, text in problems.items():
        alerts.send(cfg.monitoring.alerts, key, "system problem", [text], now)
    return problems


def ping(cfg: AppConfig) -> bool:
    """Tell the external dead-man's switch that a cycle just succeeded."""
    url = os.environ.get(PING_ENV)
    if not url:
        return False
    try:
        requests.get(url, timeout=cfg.ops.ping_timeout_s).raise_for_status()
        return True
    except requests.RequestException as exc:
        log.warning("health ping failed: %s", type(exc).__name__)  # the URL is a secret
        return False


# ------------------------------------------------------------------------ live record


def missed_dataset(symbol: str, horizon: str, role: str) -> str:
    return dataset_id("missed", role, horizon, symbol)


def count_missed(cfg: AppConfig, store: Store, since: pd.Timestamp | None = None) -> int:
    total = 0
    for name in store.datasets():
        if name.startswith("missed/"):
            frame = store.read(name)
            total += len(frame if since is None else frame[frame["ingested_at"] >= since])
    return total


def summary(cfg: AppConfig, store: Store, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """The facts behind /health and the heartbeat."""
    from wintrader.data.ohlcv import timeframe_to_timedelta

    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    status = read_status(cfg)
    bar = timeframe_to_timedelta(cfg.data.base_timeframe)
    data = {}
    for symbol in cfg.data.symbols:
        last = store.last_event_time(
            dataset_id("ohlcv", cfg.data.exchange, cfg.data.base_timeframe, symbol))
        data[symbol] = None if last is None else (last + bar).isoformat()
    forecasts = {}
    for name in store.datasets():
        if name.startswith("predictions/champion/"):
            last = store.last_event_time(name)
            forecasts[name.removeprefix("predictions/champion/")] = (
                None if last is None else (last + bar).isoformat())
    cycle_age = age_minutes(status.get(CYCLE, {}).get("last_success"), now)
    return {
        "time": now.isoformat(timespec="seconds"),
        "jobs": {job: {k: v for k, v in entry.items() if k.startswith("last_")}
                 for job, entry in status.items()},
        "last_cycle_age_min": None if cycle_age is None else round(cycle_age, 1),
        "scheduler_ok": cycle_age is not None and cycle_age <= cfg.ops.max_cycle_age_min,
        "last_closed_bar": data,
        "last_forecast": forecasts,
        "missed_forecasts_total": count_missed(cfg, store),
        "missed_forecasts_24h": count_missed(cfg, store, now - pd.Timedelta(hours=24)),
        "disk_used_pct": round(disk_used_pct(cfg.data.data_dir), 1),
    }


def heartbeat(cfg: AppConfig, store: Store, now: pd.Timestamp | None = None) -> list[str]:
    """Send the daily status message (never rate-limited away) and return its lines."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    s = summary(cfg, store, now)
    err = registry_error(cfg)
    models = "registry unreachable"
    if err is None:
        from wintrader.registry import CHAMPION, list_models

        served = [m for m in list_models(cfg) if m["role"] == CHAMPION]
        newest = max((m["trained_at"] or "" for m in served), default="") or "never"
        models = f"{len(served)} served models, newest trained {newest[:16]}"
    since = (now - pd.Timedelta(hours=24)).isoformat()
    fired = sum(1 for t in alerts._load_state(cfg.monitoring.alerts).values() if t >= since)
    bars = ", ".join(f"{k.split('/')[0]} {v[5:16] if v else 'none'}"
                     for k, v in s["last_closed_bar"].items())
    lines = [
        "scheduler OK" if s["scheduler_ok"] else
        f"SCHEDULER LATE: last cycle {s['last_cycle_age_min']} min ago",
        f"newest closed bar (UTC): {bars}",
        models,
        f"missed forecasts: {s['missed_forecasts_24h']} in 24h, "
        f"{s['missed_forecasts_total']} in total",
        f"alerts in the last 24h: {fired}",
        f"disk {s['disk_used_pct']:.0f}% used",
    ]
    for job in ("monitor", "retrain", "backup"):
        entry = s["jobs"].get(job, {})
        lines.append(f"last {job}: {entry.get('last_success', 'never')[:16]}"
                     + (f" (FAILED {entry['last_failure'][:16]})"
                        if entry.get("last_failure", "") > entry.get("last_success", "") else ""))
    alerts.send(cfg.monitoring.alerts, f"heartbeat/{now:%Y-%m-%d}", "daily status", lines, now)
    return lines


def start_watchdog_thread(cfg: AppConfig, stop: threading.Event | None = None) -> threading.Thread:
    """Run the watchdog every ``scheduler.watchdog_minutes`` in a daemon thread (used by
    the API process, which has no scheduler of its own)."""
    stop = stop or threading.Event()
    started = pd.Timestamp.now(tz="UTC")

    def loop() -> None:
        while not stop.wait(cfg.scheduler.watchdog_minutes * 60):
            try:
                watchdog(cfg, started=started)
            except Exception:  # noqa: BLE001 - the watchdog must never die
                log.exception("watchdog failed")

    thread = threading.Thread(target=loop, name="watchdog", daemon=True)
    thread.start()
    return thread
