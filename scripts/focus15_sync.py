"""Independent fourth detector for the desktop shadow study."""

import argparse
import hashlib
import logging
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests
import sync_trial as trial
from focus15_feed import API, parse
from focus15_shadow import DB as SOURCE
from focus15_shadow import ROOT, fingerprint, guard
from sync_report import publish

from wintrader.surge import PAIRS

OUT = ROOT / "reports/focus15-sync"
DB = ROOT / "data/focus15-sync.sqlite"
STOP = OUT / "stop"
STEP = trial.STEP


def check():
    guard()
    if DB.resolve() != DB or OUT.resolve() != OUT:
        raise RuntimeError("Refusing redirected storage")


def version():
    h = hashlib.sha256(fingerprint().encode())
    for name in ("focus15_sync.py", "sync_trial.py"):
        h.update((ROOT / "scripts" / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@contextmanager
def exclusive():
    import msvcrt

    with (OUT / "worker.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Synchronized worker already active") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class Checkpoint:
    def __init__(self):
        self.sessions = {p: requests.Session() for p in PAIRS}

    def fetch(self, origin):
        start = origin - 3660
        end = origin + 60
        if origin % STEP or time.time() < end:
            raise ValueError("Waiting for minute close")
        clock = self.sessions[PAIRS[0]].get(API + "/time", timeout=(1.5, 1.5))
        clock.raise_for_status()
        server = clock.json()["serverTime"] / 1000
        if server < end or abs(server - time.time()) > 4:
            raise ValueError("Exchange boundary not confirmed")

        def minutes(pair):
            r = self.sessions[pair].get(
                API + "/klines",
                params=dict(
                    symbol=pair,
                    interval="1m",
                    startTime=start * 1000,
                    endTime=end * 1000 - 1,
                    limit=62,
                ),
                timeout=(1.5, 2),
            )
            r.raise_for_status()
            return parse(r.json(), start, end)

        with ThreadPoolExecutor(max_workers=3) as pool:
            return dict(zip(PAIRS, pool.map(minutes, PAIRS), strict=True))


def run(db):
    db.execute("ATTACH DATABASE ? AS shadow", (SOURCE.as_uri() + "?mode=ro",))
    key = version()
    start, end = trial.register(db, key, fingerprint())
    feed = Checkpoint()
    logging.info("Registered %s to %s", start, end)
    published = 0.0
    last = None
    issue = False
    checked = False
    detail = ""
    while not STOP.exists():
        check()
        now = time.time()
        t = int(now) // STEP * STEP
        if last != t:
            if version() != key:
                raise RuntimeError("Protocol changed")
            issue = bool(db.execute("SELECT 1 FROM initial WHERE origin=?", (t,)).fetchone())
            checked = bool(db.execute("SELECT 1 FROM recheck WHERE origin=?", (t,)).fetchone())
            last = t
            detail = ""
        dt = now - t
        if start <= t < end:
            try:
                if not issue and dt <= trial.DEADLINE:
                    issue = trial.initial(db, t)
                    if not issue:
                        time.sleep(0.12)
                        continue
                    logging.info("Recorded initial %s after %.3fs", t, time.time() - t)
                    published = 0.0
                    detail = ""
                if issue and not checked and 60.65 <= dt <= 60 + trial.DEADLINE:
                    checked = trial.recheck(db, t, feed.fetch(t))
                    if checked:
                        logging.info("Checked %s after %.3fs", t, time.time() - t - 60)
                        detail = ""
                        published = 0.0
            except (OSError, ValueError, KeyError, sqlite3.OperationalError) as exc:
                detail = type(exc).__name__
                logging.exception("Forecast input delay")
                time.sleep(0.35)
                continue
        if time.time() - published >= 30:
            try:
                done = publish(db, OUT, time.time(), detail)
                published = time.time()
                if done:
                    return
            except Exception:
                logging.exception("Report failed")
        due = t + 60.65 if issue and not checked and dt < 60.65 else t + STEP
        time.sleep(max(0.05, min(3, due - time.time())))
    publish(db, OUT, time.time(), "Stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "stop", "status"))
    action = parser.parse_args().action
    check()
    if action == "status":
        print((OUT / "status.json").read_text())
        return
    if action == "resume" and (STOP.exists() or not DB.is_file()):
        return
    OUT.mkdir(parents=True, exist_ok=True)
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
            with closing(sqlite3.connect(DB.as_uri(), uri=True, timeout=0.5)) as db:
                run(db)
    except Exception:
        logging.exception("Synchronized detector stopped")
        raise


if __name__ == "__main__":
    main()
