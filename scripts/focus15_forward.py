"""Standalone prospective collector for the desktop checkout. No installed services."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from focus15_feed import OUT, Feed
from focus15_live_models import ARTIFACTS, NAMES, Models
from focus15_report import publish

from wintrader import focus_trial as trial

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/focus15-forward.sqlite"
STOP = OUT / "stop"
STEP = trial.STEP


def version():
    files = list(ARTIFACTS.values()) + [
        "scripts/focus15_live_models.py",
        "scripts/focus15_feed.py",
        "scripts/focus15_forward.py",
        "scripts/studio_history.py",
        *[
            f"src/wintrader/{s}.py"
            for s in ("focus_trial", "focus15", "breakout", "moves", "surge", "significant", "pulse")
        ],
    ]
    digest = hashlib.sha256()
    for rel in sorted(files):
        digest.update(rel.encode())
        digest.update((ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def check_branch():
    if (ROOT / ".git/HEAD").read_text().strip() != "ref: refs/heads/codex/wintrader-studio":
        raise RuntimeError("Only the desktop Studio branch may run this collector")
    if OUT.resolve() != OUT or DB.resolve() != DB:
        raise RuntimeError("Refusing redirected trial storage")


@contextmanager
def exclusive():
    import msvcrt

    with (OUT / "collector.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A desktop collector is already running") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def run(db):
    fingerprint = version()
    models = Models()
    feed = Feed()
    start, finish = trial.register(db, fingerprint, time.time())
    logging.info("Registered %s to %s, process %s", start, finish, os.getpid())
    last = None
    status = "Starting"
    message = ""
    published = 0.0
    failures = 0
    while not STOP.exists():
        check_branch()
        now = time.time()
        origin = int(now) // STEP * STEP
        # Wait for the exchange boundary. Retry transient delays without late issuance.
        if origin != last and now >= origin + 0.75:
            try:
                if version() != fingerprint:
                    raise RuntimeError("Protocol changed on disk")
                end = min(origin, finish)
                minute = feed.fetch(end)
                if start <= origin < finish and time.time() <= origin + trial.TIMELY:
                    predictions = models.predict(minute, origin)
                    if trial.record(db, origin, predictions, NAMES):
                        logging.info(
                            "Issued all models at %s after %.3fs", origin, time.time() - origin
                        )
                elif last is None and origin < start:
                    models.predict(minute, origin)

                def close(pair, target, minute=minute):
                    stamp = pd.Timestamp(target, unit="s", tz="UTC")
                    if stamp not in minute[pair].index:
                        return feed.historical_close(pair, target)
                    return float(minute[pair].at[stamp, "close"])

                count = trial.settle(db, end, close)
                if count:
                    logging.info("Resolved %s coin outcomes through %s", count, end)
                feed.save()
                last = origin
                status = "Complete" if origin >= finish else "Monitoring"
                message = ""
                failures = 0
                published = 0.0
            except (OSError, ValueError, KeyError, sqlite3.OperationalError) as exc:
                logging.exception("Feed or storage delayed")
                failures += 1
                status = "Retrying"
                message = type(exc).__name__
                published = 0.0
        if time.time() - published >= 30:
            try:
                publish(db, OUT, NAMES, status, message)
                published = time.time()
            except OSError:
                logging.exception("Report busy")
        if status == "Complete":
            return
        if failures:
            delay = min(30, 0.5 * 2 ** min(failures, 6))
        else:
            delay = min(
                5, max(0.05, (origin if last != origin else origin + STEP) + 0.75 - time.time())
            )
        time.sleep(delay)
    publish(db, OUT, NAMES, "Stopped", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "stop", "status"])
    args = parser.parse_args()
    check_branch()
    if args.action == "status":
        print(json.loads((OUT / "status.json").read_text(encoding="utf8")))
        return
    OUT.mkdir(exist_ok=True, parents=True)
    if args.action == "stop":
        STOP.touch()
        return
    logging.basicConfig(
        filename=OUT / "collector.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    with exclusive():
        STOP.unlink(missing_ok=True)
        DB.parent.mkdir(exist_ok=True)
        with closing(sqlite3.connect(DB)) as db:
            try:
                run(db)
            except Exception:
                logging.exception("Collector stopped")
                raise


if __name__ == "__main__":
    main()
