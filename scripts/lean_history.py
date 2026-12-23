"""How often did the next candle follow the site's "most checks point up/down" label?

Writes results/lean_history.csv, quoted in the simple view. Same checks, same rule and
same periods as scripts/confluence_study.py. Run from the checkout root after it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from confluence_study import EDGES, NAMES, pooled  # noqa: E402
from multiframe_direction_cost import PAIRS, read  # noqa: E402

from wintrader.confluence import VOTERS  # noqa: E402

AGREE = 0.75  # share of checks on one side before most of them "point up" or "down"


def main() -> None:
    raw = {p: read(p) for p in PAIRS}
    rows = []
    for m, frame in NAMES.items():
        z = pooled(raw, m)
        z = z[z.index >= EDGES[0]]
        use = [c for c in z.columns
               if not c.startswith("btc_") and c.partition("_")[2] in VOTERS]
        side = np.sign(z[use].to_numpy())
        for name, sign in (("up", 1), ("down", -1)):
            k = z[(side == sign).mean(axis=1) >= AGREE]
            right = float((k.direction == sign).mean() * 100)
            rows.append({"frame": frame, "lean": name, "n": len(k), "right_pct": round(right, 2),
                         "opposite_pct": round(float((k.direction == -sign).mean() * 100), 2),
                         "share_of_candles_pct": round(100 * len(k) / len(z), 1)})
    out = pd.DataFrame(rows)
    out.to_csv("results/lean_history.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()