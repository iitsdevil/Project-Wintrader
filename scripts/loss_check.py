"""Does the card's range still hold for someone who buys partway through a candle?

Rules: docs/RESEARCH_LOG.md (2026-12-17). Stored one-minute prices only, none after
2026-02-13. Writes results/loss_check.csv, which the loss calculator reads.
Run from the checkout root: python scripts/loss_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from multiframe_direction_cost import PAIRS, UTC, read  # noqa: E402
from range_history import MAIN, both, closes, seconds  # noqa: E402

from wintrader import pulse  # noqa: E402
from wintrader import range_trial as trial  # noqa: E402

INSIDE, WORSE = (0.75, 0.85), (0.075, 0.125)


def by_close(minutes: pd.DataFrame) -> pd.DataFrame:
    """Every minute, indexed by its close time in seconds. Missing minutes stay empty."""
    out = minutes[["c", "lo"]].copy()
    out.index = (out.index - UTC("1970-01-01")) // pd.Timedelta(seconds=1) + 60
    return out.reindex(range(out.index[0], out.index[-1] + 1, 60))


def starts(minute: pd.DataFrame, ranges: pd.DataFrame, step: int) -> pd.DataFrame:
    """One row per minute someone could buy: the range known then, as a percentage of the
    close it was built from, and what the price did over one full period from that minute."""
    n = step // 60
    d = pd.DataFrame({"move": minute.c.shift(-n) / minute.c - 1,
                      "dip": minute.lo.rolling(n).min().shift(-n) / minute.c - 1})
    d["origin"] = d.index // step * step
    edges = ranges.set_index("origin")
    d["low"] = d.origin.map(edges.new_low / edges.price - 1)
    d["high"] = d.origin.map(edges.new_high / edges.price - 1)
    return d


def main() -> None:
    start, end = map(seconds, MAIN)
    rows = []
    for pair in PAIRS:
        raw = read(pair)
        minute = by_close(raw)
        for h in trial.FRAMES:
            step = pulse.STEPS[h]
            ranges = both(closes(raw, step), pair, h, start, end)
            every = starts(minute, ranges, step)
            d = every[(every.index >= start) & (every.index + step <= end)].dropna()
            inside, worse = d.move.between(d.low, d.high), d.move < d.low
            opens = d.index == d.origin
            # The same numbers as the range replay when bought exactly at a candle close.
            replay = ranges.outcome.between(ranges.new_low, ranges.new_high).mean()
            assert abs(inside[opens].mean() - replay) < 0.001
            late = d.index - d.origin >= 0.75 * step
            worst = every.move.idxmin()
            rows.append({
                "coin": pair[:-4], "horizon": h, "starts": len(d),
                "inside": inside.mean(), "worse": worse.mean(),
                "inside_at_close": inside[opens].mean(), "worse_at_close": worse[opens].mean(),
                "inside_late": inside[late].mean(), "worse_late": worse[late].mean(),
                "dips_below": (d.dip < d.low).mean(),
                "one_in_100": float(np.quantile(d.move / d.low.abs(), 0.01)),
                "typical_low": d.low.median(), "worst": every.move[worst],
                "worst_at": pd.to_datetime(worst, unit="s").strftime("%Y-%m-%d %H:%M"),
                "since": pd.to_datetime(every.move.first_valid_index(), unit="s").strftime("%Y-%m"),
                "holds": INSIDE[0] <= inside.mean() <= INSIDE[1]
                and WORSE[0] <= worse.mean() <= WORSE[1]})
            print(pair, h, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("results/loss_check.csv", index=False, float_format="%.5f")
    print(out.round(4).T.to_string())
    print("wording allowed:", bool(out.holds.all()))


if __name__ == "__main__":
    main()
