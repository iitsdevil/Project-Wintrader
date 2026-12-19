"""Branch-only prospective shadow trial. No live database, settings or orders."""

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from focus15_feed import Feed
from focus15_forward import check_branch, version
from shadow_models import NAMES, Candidates, credits
from shadow_report import publish
from shadow_stream import Stream

from wintrader import focus_trial as trial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/focus15-shadow"
DB = ROOT / "data/focus15-shadow.sqlite"
STOP = OUT / "stop"
STEP = trial.STEP


def fingerprint():
    digest = hashlib.sha256(version().encode())
    for path in (
        "scripts/focus15_shadow.py",
        "scripts/shadow_stream.py",
        "scripts/shadow_models.py",
        "src/wintrader/focus_review.py",
        "results/focus15-shadow/levels.json",
        "results/focus15-shadow/ranges.txt",
    ):
        digest.update((ROOT / path).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def guard():
    check_branch()
    if DB.resolve() != DB or OUT.resolve() != OUT:
        raise RuntimeError("Redirected shadow storage")


@contextmanager
def exclusive():
    import msvcrt

    with (OUT / "worker.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Shadow worker already active") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def register(db, key, now):
    start, finish = trial.register(db, key, now)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS signals(origin INTEGER,pair TEXT,usable INTEGER,
            payload TEXT NOT NULL,PRIMARY KEY(origin,pair));
        CREATE TRIGGER IF NOT EXISTS signals_u BEFORE UPDATE ON signals
            BEGIN SELECT RAISE(ABORT,'immutable'); END;
        CREATE TRIGGER IF NOT EXISTS signals_d BEFORE DELETE ON signals
            BEGIN SELECT RAISE(ABORT,'immutable'); END;
    """)
    return start, finish


def issue(db, origin, predictions, signals, clock=time.time):
    if set(signals) != set(trial.PAIRS):
        raise ValueError("Incomplete signals")
    if db.execute("SELECT 1 FROM issued WHERE origin=?", (origin,)).fetchone():
        return False
    with db:
        db.executemany(
            "INSERT INTO signals VALUES(?,?,?,?)",
            [
                (origin, p, int(s["usable"]), json.dumps(s, allow_nan=False))
                for p, s in signals.items()
            ],
        )
        if trial.record(db, origin, predictions, NAMES, clock):
            return True
        db.rollback()
        return False


def run(db):
    key = fingerprint()
    models = Candidates()
    # Only read the old cache at startup. Never call Feed.save on this instance.
    feed = Feed()
    stream = Stream()
    start, end = register(db, key, time.time())
    logging.info("Shadow registered %s to %s, PID %s", start, end, os.getpid())
    threading.Thread(target=stream.listen, daemon=True).start()
    last = None
    published = 0.0
    detail = ""
    failures = 0
    frozen_at = None
    frozen = {}
    while not STOP.exists():
        guard()
        now = time.time()
        origin = int(now) // STEP * STEP
        if now >= origin + STEP - 4 and frozen_at != origin + STEP:
            frozen_at = origin + STEP
            frozen = stream.snapshot(frozen_at)
        if origin != last and now >= origin + 0.8:
            if fingerprint() != key:
                raise RuntimeError("Frozen code changed")
            try:
                until = min(origin, end)
                frames = feed.fetch(until)
                if start <= origin < end and time.time() <= origin + trial.TIMELY:
                    signals = (
                        frozen
                        if frozen_at == origin
                        else {
                            p: dict(usable=False, reason="Missed pre-close capture")
                            for p in trial.PAIRS
                        }
                    )
                    predictions = models.predict(frames, origin, signals, credits(db, origin))
                    if issue(db, origin, predictions, signals):
                        logging.info("Issued %s after %.3f s", origin, time.time() - origin)
                elif origin < start and last is None:
                    models.predict(frames, origin, stream.snapshot(origin), {})
                    logging.info("Warm-up complete")

                def close(pair, target, frames=frames):
                    t = pd.Timestamp(target, unit="s", tz="UTC")
                    if t in frames[pair].index:
                        return float(frames[pair].at[t, "close"])
                    return feed.historical_close(pair, target)

                trial.settle(db, until, close)
                last = origin
                failures = 0
                detail = ""
            except (OSError, ValueError, KeyError, sqlite3.OperationalError) as exc:
                logging.exception("Retrying shadow cycle")
                failures += 1
                detail = type(exc).__name__
            published = 0.0
        done = last is not None and last >= end
        if time.time() - published >= 30 or done:
            try:
                publish(db, OUT, stream, "Complete" if done else "Monitoring", detail)
                published = time.time()
            except OSError:
                logging.exception("Report unavailable")
        if done:
            return
        due = (origin if last != origin else origin + STEP) + 0.8
        if frozen_at != origin + STEP:
            due = min(due, origin + STEP - 4)
        time.sleep(
            min(30, 0.5 * 2 ** min(failures, 6)) if failures else min(3, max(0.05, due - time.time()))
        )
    publish(db, OUT, stream, "Stopped", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "stop", "status", "resume"])
    action = parser.parse_args().action
    guard()
    if action == "status":
        print((OUT / "status.json").read_text())
        return
    if action == "resume" and (STOP.exists() or not DB.exists()):
        return
    OUT.mkdir(exist_ok=True, parents=True)
    if action == "stop":
        STOP.touch()
        return
    logging.basicConfig(
        filename=OUT / "worker.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        with exclusive():
            if action == "run":
                STOP.unlink(missing_ok=True)
            if STOP.exists():
                return
            DB.parent.mkdir(exist_ok=True)
            with closing(sqlite3.connect(DB)) as db:
                run(db)
    except Exception:
        logging.exception("Shadow collector stopped")
        raise


if __name__ == "__main__":
    main()
