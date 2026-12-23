"""Test and ship the 5-minute price range. Rules: docs/RESEARCH_LOG.md, 2026-12-22 (part A).

From the checkout root, once: python scripts/five_minutes.py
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

H = "5m"


def prepare(pair: str) -> None:
    b = study.bars_of(study.read(pair), pulse.STEPS[H])
    assert b.index.max() <= study.DECIDE[1]
    b.to_parquet(study.CACHE / f"{pair}-{H}.parquet")


def old_from_any_minute(pair: str) -> dict[str, object]:
    """The fallback: how adaptive-1 itself does, from every starting minute."""
    b = pd.read_parquet(study.CACHE / f"{pair}-{H}.parquet")
    d = study.compare(b, pair, H, lr.load(H, study.CACHE / "decide-trees"), *study.DECIDE)
    d = d.assign(new_low=d.old_low, new_high=d.old_high)
    s = study.starts(pd.read_parquet(study.CACHE / f"{pair}-minutes.parquet"), d, pulse.STEPS[H])
    s = s[(s.index >= study.DECIDE[0]) & (s.index + pulse.STEPS[H] <= study.DECIDE[1])].dropna()
    return {"pair": pair, "inside": s.move.between(s.low, s.high).mean(),
            "below": (s.move < s.low).mean()}


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(prepare, lr.PAIRS))
    out = pd.DataFrame(study.decide_one(("trees", H)))
    out.to_csv(study.OUT / "decide_5m.csv", index=False, float_format="%.6f")
    print(out.round(4).to_string())
    print(pd.DataFrame([old_from_any_minute(p) for p in lr.PAIRS]).round(4).to_string())
    if not out.passed.all():
        return
    study.fit("trees", *study.training(study.stored(H), H, study.DECIDE[1]), H, study.OUT)
    f = lr.load(H, study.OUT)
    d = pd.concat([study.compare(study.fetched(p, H), p, H, f, *study.AFTER[H]) for p in lr.PAIRS])
    after = pd.DataFrame([{"horizon": H, "model": "trees", **study.describe(d)}])
    after.to_csv(study.OUT / "after_5m.csv", index=False, float_format="%.6f")
    print(after.round(4).to_string())


if __name__ == "__main__":
    main()
