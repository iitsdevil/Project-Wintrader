"""Live range trial: progress while it runs, the registered verdict once it has ended.

Run from the checkout root: python scripts/range_trial.py
"""

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from wintrader import range_trial as trial
from wintrader.config import load_config
from wintrader.web.summary import exchange_pair


def main() -> None:
    cfg = load_config("configs/default.yaml")
    pairs = [exchange_pair(s) for s in cfg.data.symbols]
    db = Path(cfg.data.data_dir) / "pulse.sqlite"
    with sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True) as con:
        rows = trial.paired(con, start=0 if time.time() < trial.START else trial.START)
    print(f"trial: {datetime.fromtimestamp(trial.START, UTC)} to "
          f"{datetime.fromtimestamp(trial.END, UTC)}")
    if time.time() < trial.END + 4 * 3600:
        # Scores stay sealed, so nobody can stop the trial at a lucky moment.
        print("finished candles with both ranges:")
        print(rows.groupby(["horizon", "pair"]).size().to_string() if len(rows) else "none yet")
        return
    for h in trial.FRAMES:
        print(trial.judge(rows, h, pairs))


if __name__ == "__main__":
    main()
