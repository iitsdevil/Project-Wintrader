"""Verify that the replay matches archived Surge results and frozen range-break scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from magnitude_scores import CACHE, PAIRS, ROOT, publish

from wintrader import range_trial, significant


def main():
    yearly = pd.read_csv(ROOT / "event_years.csv")
    old = pd.read_csv(Path("results/surge.csv"))
    current = yearly.loc[yearly.model == "surge"].copy()
    current["period"] = current.year.astype(str)
    check = current.merge(old, on=["period", "pair", "h"], validate="one_to_one")
    if len(check) != 30:
        raise ValueError("Incomplete baseline check")
    for key in ("events", "n", "brier"):
        np.testing.assert_allclose(check[key + "_x"], check[key + "_y"], atol=5.1e-9, rtol=0)
    print("Reproduced all 30 archived Surge comparisons")
    for h in range_trial.FRAMES:
        d = pd.read_parquet(CACHE / f"predictions-{h}-2026.parquet")
        origins = d.loc[d.evaluation].index.unique()
        bars = {p: pd.read_parquet(CACHE / f"{p}-{h}.parquet") for p in PAIRS}
        for t in origins[[0, len(origins) // 2, -1]]:
            results = significant.predict_breakout(bars, h, t)
            np.testing.assert_allclose(
                [r["probability_outside"] for r in results],
                d.loc[t].sort_values("coin").breakout,
                rtol=0,
                atol=1e-9,
            )
        print(h, "frozen, single-origin and batch scores agree")
    publish()


if __name__ == "__main__":
    main()
