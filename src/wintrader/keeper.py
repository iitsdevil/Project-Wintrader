"""Keeps the always-on parts of this PC alive and says so when one stops.

On 2026-12-22 the PC ran out of memory, two of the four 15-minute trials crashed and nobody
noticed for almost two hours. Both background programs (the site and the scheduler) now look
every few minutes, so each also covers for the other:

* a trial whose status file has gone quiet: started again the way sign-in starts it
* the site's recorder: no new 5-minute price range
* memory about to run out

Nothing here creates a forecast. Candles that closed while a trial was down stay missed.
If the whole PC is off, only the outside check (``ops.ping``) can tell you.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

from wintrader.config import AppConfig
from wintrader.monitor import alerts

log = logging.getLogger(__name__)
TRIALS = ("focus15-forward", "focus15-shadow", "focus15-sync", "focus15-variants")
SHORTCUT = "Wintrader Desktop 15m Trial.lnk"
QUIET_S = 600  # a healthy trial updates its status about once a minute
RANGE_S = 900  # a range is saved every 5 minutes
RETRY_S = 1800
LOW_GB = 3.0  # memory Windows can still hand out
TRIAL_GB = 1.0  # what one trial needs
GRACE_S = 300  # after sign-in everything is still starting
EVERY_S = 300
_last_restart = 0.0
current: list[str] = []  # what the last look found, shown on the site


def load_env(root: Path) -> None:
    """Take the alert settings from ``.env``. Read again on every look, so new settings work
    without a restart. Only our own names are taken, and values are never logged."""
    try:
        lines = (root / ".env").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for line in lines:
        name, sep, value = line.partition("=")
        if sep and name.strip().startswith("WINTRADER_"):
            os.environ[name.strip()] = value.strip().strip("\"'")


def quiet_trials(root: Path, now: float) -> list[str]:
    """Trials that should be running and have not updated their status for ten minutes."""
    out = []
    for name in TRIALS:
        folder = root / "reports" / name
        if (folder / "stop").exists():
            continue
        try:
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # never started on this PC, or being written right now
        if status.get("status") != "Complete" and now - float(status.get("heartbeat", 0)) > QUIET_S:
            out.append(name)
    return out


def recorder_age(db: Path, now: float) -> float | None:
    """Seconds since the newest 5-minute range was saved. None without a record."""
    if not db.is_file():
        return None
    try:
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as con:
            newest = con.execute("SELECT max(issued) FROM ranges WHERE horizon='5m'").fetchone()[0]
    except sqlite3.Error:
        return None
    return None if newest is None else now - float(newest)


def free_memory_gb() -> float | None:
    """Memory Windows can still promise to programs (RAM plus page file)."""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("ram", "ram_free", "commit", "commit_free",
                                              "virtual", "virtual_free", "extended")]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.commit_free / 2**30


def restart_trials() -> bool:
    """Open the sign-in shortcut through Explorer, so the trials do not belong to this program
    and survive it. A trial that is still running refuses a second copy of itself."""
    link = (Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup"
            / SHORTCUT)
    if sys.platform != "win32" or not link.is_file():
        return False
    subprocess.Popen(["explorer.exe", str(link)])
    return True


def check(cfg: AppConfig, root: Path, now: float | None = None) -> dict[str, str]:
    """One look. Returns the problems found, each also sent as an alert (rate-limited)."""
    global _last_restart, current
    now = time.time() if now is None else now
    load_env(root)
    problems: dict[str, str] = {}
    memory = free_memory_gb()
    if memory is not None and memory < LOW_GB:
        problems["watchdog/memory"] = (
            f"The PC is almost out of memory ({memory:.1f} GB left). Close programs you are not "
            "using, or Wintrader may stop recording.")
    age = recorder_age(cfg.data.data_dir / "pulse.sqlite", now)
    if age is not None and age > RANGE_S:
        problems["watchdog/recorder"] = (
            f"The site has not saved a price range for {age / 60:.0f} minutes.")
    quiet = quiet_trials(root, now)
    if quiet:
        text = f"{len(quiet)} of the {len(TRIALS)} trials stopped: {', '.join(quiet)}."
        if now - _last_restart < RETRY_S:
            text += " A restart was tried and has not worked yet."
        elif memory is not None and memory < LOW_GB + TRIAL_GB * len(quiet):
            text += " Not restarted: too little free memory. Close programs you are not using."
        elif restart_trials():
            _last_restart = now
            text += " Restarting them now. Candles missed meanwhile stay missed."
        else:
            text += " They could not be restarted. Sign out of Windows and in again."
        log.warning(text)
        problems["watchdog/trials"] = text
    current = list(problems.values())
    for key, text in problems.items():
        alerts.send(cfg.monitoring.alerts, key, "needs attention", [text])
    return problems


def start(cfg: AppConfig, root: Path, stop: threading.Event) -> threading.Thread:
    """Look every five minutes in the background, first after a grace period."""

    def loop() -> None:
        wait = GRACE_S
        while not stop.wait(wait):
            wait = EVERY_S
            try:
                check(cfg, root)
            except Exception:  # noqa: BLE001 - the watcher must never die
                log.exception("The watcher failed")

    load_env(root)
    thread = threading.Thread(target=loop, name="keeper", daemon=True)
    thread.start()
    return thread
