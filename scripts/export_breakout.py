"""Freeze only the already-scored 2026 range-break fits, without adding training rows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from magnitude_replay import CACHE, PAIRS, fit_binary, pool

from wintrader import range_trial, significant


def export(h):
    _, data = pool(h)
    cols = significant.MODELS["combined"]
    train = data.loc[data.target < pd.Timestamp("2025-11-01", tz="UTC")].dropna(
        subset=cols + ["event", "breach"]
    )
    model = fit_binary(train, cols, "breach", 2026)
    saved = pd.read_parquet(CACHE / f"predictions-{h}-2026.parquet")
    gates = {}
    for i, pair in enumerate(PAIRS):
        rows = saved.loc[saved.coin == i]
        x = data.loc[data.coin == i, cols].loc[rows.index]
        np.testing.assert_allclose(model.predict(x, num_threads=3), rows.breakout, atol=1e-9, rtol=0)
        gates[pair] = rows.loc[~rows.evaluation, "breakout"].quantile([0.90, 0.975]).tolist()
    root = Path("results/magnitude/models")
    root.mkdir(parents=True, exist_ok=True)
    model.save_model(str(root / f"{h}.txt"))
    (root / f"{h}.json").write_text(json.dumps(gates, indent=2), encoding="utf8")
    print(h, "reproduced", len(saved), "held-out and validation probabilities")


if __name__ == "__main__":
    for h in range_trial.FRAMES:
        export(h)
