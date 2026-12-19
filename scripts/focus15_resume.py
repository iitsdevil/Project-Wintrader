"""Windows sign-in entry point. Resume only the existing desktop forward trial."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path


def resume():
    root = Path(__file__).resolve().parents[1]
    head = root / ".git/HEAD"
    if not head.is_file() or head.read_text().strip() != "ref: refs/heads/codex/wintrader-studio":
        return
    from focus15_forward import DB, NAMES, OUT, STOP, check_branch, exclusive, publish, run, version

    check_branch()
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
