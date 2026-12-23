"""The loss calculator's claims, measured for the learned range (docs/RESEARCH_LOG.md, 2026-12-22).

Uses the models trained to 2025-01-01 on candles they never saw, up to 2026-02-13. The worst
drop covers all stored history before the lock. Needs the cache made by learned_range.py and
five_minutes.py. From the checkout root: python scripts/learned_loss_check.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import learned_range as study  # noqa: E402

from wintrader import learned_range as lr  # noqa: E402
from wintrader import pulse  # noqa: E402


def check(job: tuple[str, str]) -> dict[str, object]:
    pair, h = job
    b = pd.read_parquet(study.CACHE / f"{pair}-{h}.parquet")
    minute = pd.read_parquet(study.CACHE / f"{pair}-minutes.parquet")
    assert minute.index.max() <= study.DECIDE[1]
    d = study.compare(b, pair, h, lr.load(h, study.CACHE / "decide-trees"), *study.DECIDE)
    every = study.starts(minute, d, pulse.STEPS[h])
    s = every[(every.index >= study.DECIDE[0])
              & (every.index + pulse.STEPS[h] <= study.DECIDE[1])].dropna()
    worst = every.move.idxmin()
    return {"coin": pair[:-4], "horizon": h, "starts": len(s),
            "inside": s.move.between(s.low, s.high).mean(), "worse": (s.move < s.low).mean(),
            "dips_below": (s.dip < s.low).mean(), "worst": every.move[worst],
            "worst_at": pd.to_datetime(worst, unit="s").strftime("%Y-%m-%d %H:%M"),
            "since": pd.to_datetime(every.move.first_valid_index(), unit="s").strftime("%Y-%m")}


def main() -> None:
    with ProcessPoolExecutor(2) as pool:
        d = pd.DataFrame(list(pool.map(check, [(p, h) for p in lr.PAIRS for h in lr.FRAMES])))
    d.to_csv(study.OUT / "loss_check.csv", index=False, float_format="%.5f")
    print(d.round(4).to_string())


if __name__ == "__main__":
    main()
