"""Windows sign-in entry point for previously registered desktop trials."""

from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

# The math library sets aside about 30 MB per processor core, twice, in every program. Nothing
# here needs that, and one thread gives the same forecasts (checked bit by bit, 2026-12-23).
# Must come before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def resume_shadow(root):
    database = root / "data/focus15-shadow.sqlite"
    out = root / "reports/focus15-shadow"
    if not database.is_file() or (out / "stop").exists():
        return
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT finish FROM trial WHERE id=1").fetchone()
        if not row or (
            time.time() >= row[0]
            and not db.execute("""
            SELECT 1 FROM issued LEFT JOIN outcomes USING(origin,pair)
            WHERE outcomes.origin IS NULL LIMIT 1""").fetchone()
        ):
            return
    subprocess.Popen(
        [str(root / ".venv/Scripts/pythonw.exe"), "-B", "scripts/focus15_shadow.py", "resume"],
        cwd=root,
    )


def resume_sync(root):
    database = root / "data/focus15-sync.sqlite"
    source = root / "data/focus15-shadow.sqlite"
    if not database.is_file() or not source.is_file():
        return
    if any(
        (root / "reports" / name / "stop").exists() for name in ("focus15-sync", "focus15-shadow")
    ):
        return
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT finish FROM registration WHERE id=1").fetchone()
        if not row:
            return
        if time.time() >= row[0]:
            db.execute("ATTACH DATABASE ? AS shadow", (source.as_uri() + "?mode=ro",))
            if not db.execute("""
                SELECT 1 FROM initial LEFT JOIN shadow.outcomes o USING(origin,pair)
                WHERE o.origin IS NULL LIMIT 1""").fetchone():
                return
    subprocess.Popen(
        [str(root / ".venv/Scripts/pythonw.exe"), "-B", "scripts/focus15_sync.py", "resume"],
        cwd=root,
    )


def resume_variants(root):
    trials = ("focus15-shadow", "focus15-sync", "focus15-variants")
    if any((root / "reports" / trial / "stop").exists() for trial in trials):
        return
    if not all((root / "data" / f"{trial}.sqlite").is_file() for trial in trials):
        return
    path = root / "data/focus15-variants.sqlite"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT finish FROM protocol WHERE id=1").fetchone()
        if not row:
            return
        if time.time() >= row[0]:
            source = root / "data/focus15-shadow.sqlite"
            db.execute("ATTACH DATABASE ? AS shadow", (source.as_uri() + "?mode=ro",))
            if not db.execute("""
                SELECT 1 FROM calls LEFT JOIN shadow.outcomes o USING(origin,pair)
                WHERE delay=0 AND o.origin IS NULL LIMIT 1""").fetchone():
                return
    subprocess.Popen(
        [str(root / ".venv/Scripts/pythonw.exe"), "-B", "scripts/focus15_variants.py", "resume"],
        cwd=root,
    )


def resume():
    root = Path(__file__).resolve().parents[1]
    head = root / ".git/HEAD"
    if not head.is_file() or head.read_text().strip() != "ref: refs/heads/codex/wintrader-studio":
        return
    from focus15_forward import DB, NAMES, OUT, STOP, check_branch, exclusive, publish, run, version

    check_branch()
    try:
        resume_shadow(root)
    except (OSError, sqlite3.Error):
        # A missing dependency or damaged secondary ledger must never block the original.
        logging.getLogger(__name__).exception("Could not resume the separate shadow trial")
    try:
        resume_sync(root)
    except (OSError, sqlite3.Error):
        logging.getLogger(__name__).exception("Could not resume the synchronized detector")
    try:
        resume_variants(root)
    except (OSError, sqlite3.Error):
        logging.getLogger(__name__).exception("Could not resume the three watch variants")
    if not DB.is_file() or STOP.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=OUT / "collector.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        with exclusive(), closing(sqlite3.connect(DB.as_uri() + "?mode=rw", uri=True)) as db:
            if STOP.exists():
                return
            row = db.execute("SELECT finish,version FROM trial WHERE id=1").fetchone()
            if row is None or row[1] != version():
                raise ValueError("No matching frozen desktop trial")
            if (
                time.time() >= row[0]
                and not db.execute("""
                SELECT 1 FROM issued LEFT JOIN outcomes USING(origin,pair)
                WHERE outcomes.origin IS NULL LIMIT 1""").fetchone()
            ):
                publish(db, OUT, NAMES, "Complete", "")
                return
            logging.info("Windows sign-in resume, process %s", os.getpid())
            run(db)
    except RuntimeError as exc:
        if str(exc) == "A desktop collector is already running":
            logging.info("Sign-in skipped. Desktop collector is already running.")
            return
        logging.exception("Desktop resume failed")
        raise
    except Exception:
        logging.exception("Desktop resume failed")
        raise


if __name__ == "__main__":
    resume()
