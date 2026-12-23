"""Run the three checkpoint policies as an independent desktop-only observer."""

import argparse
import hashlib
import json
import logging
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import focus15_sync as sync
import lightgbm as lgb
import pandas as pd
import requests
import variant_trial as trial
from checkpoint_data import COLS, FIELDS, validate
from focus15_feed import API, parse

from wintrader.surge import PAIRS

ROOT = sync.ROOT
OUT = ROOT / "reports/focus15-variants"
DB = ROOT / "data/focus15-variants.sqlite"
STOP = OUT / "stop"
LEVELS = ROOT / "results/drop-review/limits-2026.json"
MODELS = {i: ROOT / f"results/focus15-variants/2026-pool-{i // 60}.txt" for i in (120, 180)}


def guard():
    sync.check()
    if DB.resolve() != DB or OUT.resolve() != OUT:
        raise RuntimeError("Refusing redirected trial storage")


def version():
    h = hashlib.sha256(sync.version().encode())
    for name in ("focus15_variants", "variant_trial", "checkpoint_data", "checkpoint_models"):
        h.update((ROOT / f"scripts/{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    for path in [LEVELS, *MODELS.values()]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@contextmanager
def exclusive():
    import msvcrt

    with (OUT / "worker.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Variants already running") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def attach(db):
    for name, path in (("shadow", sync.SOURCE), ("synced", sync.DB)):
        db.execute(f"ATTACH DATABASE ? AS {name}", (path.as_uri() + "?mode=ro",))


class Feed:
    def __init__(self):
        self.sessions = {k: requests.Session() for k in [*PAIRS, "clock"]}
        self.trees = {i: lgb.Booster(model_file=str(path)) for i, path in MODELS.items()}
        self.levels = {p: v["ranges"] for p, v in json.loads(LEVELS.read_text()).items()}
        self.history = {}

    def candles(self, p, begin, end, interval):
        params = dict(
            symbol=p,
            interval=interval,
            startTime=begin * 1000,
            endTime=end * 1000 - 1,
            limit=(end - begin) // (60 if interval == "1m" else 1),
        )
        r = self.sessions[p].get(API + "/klines", params=params, timeout=(1.5, 2))
        r.raise_for_status()
        rows = r.json()
        if interval == "1m":
            return parse(rows, begin, end)
        x = pd.DataFrame(rows)[COLS].set_axis(FIELDS, axis=1).astype(float)
        return validate(x, begin, end - begin, 1000)

    def fetch(self, t, delay, prices):
        end = t + delay
        if t % 900 or delay not in (15, 30, 120, 180) or time.time() < end:
            raise ValueError("Waiting for close")
        response = self.sessions["clock"].get(API + "/time", timeout=(1.5, 1.5))
        response.raise_for_status()
        server = response.json()["serverTime"] / 1000
        if server < end or abs(server - time.time()) > 4:
            raise ValueError("Exchange boundary not confirmed")

        def read(p):
            if delay >= 120:
                return self.candles(p, t - 3660, end, "1m"), None
            prior = self.history.get(p)
            if prior is None or prior[0] != t:
                self.history[p] = (t, self.candles(p, t - 3660, t, "1m"))
            return self.history[p][1], self.candles(p, t, end, "1s")

        with ThreadPoolExecutor(3) as pool:
            inputs = dict(zip(PAIRS, pool.map(read, PAIRS), strict=True))
        return trial.observe(
            t,
            delay,
            prices,
            {p: x[0] for p, x in inputs.items()},
            {p: x[1] for p, x in inputs.items()},
            self.trees,
        )


def run(db):
    from variant_report import publish

    attach(db)
    feed = Feed()
    key = version()
    start, end = trial.register(db, key, sync.version(), sync.fingerprint())
    logging.info("Registered %s to %s", start, end)
    last = None
    published = 0.0
    detail = ""
    while not STOP.exists():
        guard()
        now = time.time()
        t = int(now) // 900 * 900
        if t != last:
            if version() != key:
                raise RuntimeError("Trial inputs changed")
            seen = {r[0] for r in db.execute("SELECT DISTINCT delay FROM calls WHERE origin=?", (t,))}
            last = t
            detail = ""
        due = t + 900
        if start <= t < end:
            for delay in trial.TIMES:
                if delay in seen or now > t + delay + trial.LIMIT or (delay and 0 not in seen):
                    continue
                due = t + delay + (0 if delay in (0, 60) else 0.6)
                if now < due:
                    break
                try:
                    signals = None if delay in (0, 60) else feed.fetch(t, delay, trial.prices(db, t))
                    if trial.record(db, t, delay, feed.levels, signals):
                        seen.add(delay)
                        logging.info(
                            "Recorded %s +%ss after %.3fs", t, delay, time.time() - t - delay
                        )
                        detail = ""
                        published = 0.0
                    else:
                        time.sleep(0.1)
                except (OSError, ValueError, KeyError, IndexError, sqlite3.OperationalError) as exc:
                    detail = type(exc).__name__
                    logging.exception("Delayed checkpoint %s +%s", t, delay)
                    time.sleep(0.3)
                break
            if due <= now:
                continue
        # Leave a clear window for the next decision even late in the trial.
        if time.time() - published >= 30 and due - time.time() > 4:
            try:
                if publish(db, OUT, time.time(), detail):
                    return
                published = time.time()
            except Exception:
                logging.exception("Variant report failed")
                published = time.time() - 20
        time.sleep(max(0.04, min(3, due - time.time())))
    publish(db, OUT, time.time(), "Stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "status", "stop"))
    action = parser.parse_args().action
    guard()
    if action == "status":
        print((OUT / "status.json").read_text())
        return
    if action == "resume" and (STOP.exists() or not DB.is_file()):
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
            with closing(sqlite3.connect(DB.as_uri(), uri=True, timeout=0.5)) as db:
                run(db)
    except Exception:
        logging.exception("Variant worker stopped")
        raise


if __name__ == "__main__":
    main()
