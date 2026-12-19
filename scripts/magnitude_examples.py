"""Publish a fixed, contiguous sample from the desktop replay for visual inspection."""

import json
from pathlib import Path

import pandas as pd
from magnitude_scores import CACHE, NAMES, PAIRS

from wintrader import pulse, range_trial


def examples(h):
    data = pd.read_parquet(CACHE / f"predictions-{h}-2026.parquet")
    result = {}
    for i, pair in enumerate(PAIRS):
        f = data.loc[data.coin == i]
        scores = NAMES + (["breakout"] if h in range_trial.FRAMES else [])
        levels = f.loc[~f.evaluation, scores].quantile([0.9, 0.975])
        recent = f.loc[f.evaluation].tail(120)
        result[pair] = dict(
            thresholds=levels.to_dict(orient="list"),
            times=[int(t.timestamp()) for t in recent.index],
            outcomes=recent["size"].tolist(),
            outside=recent.breach.tolist() if "breach" in recent else [],
            scores=recent[scores].to_dict(orient="list"),
        )
    return result


if __name__ == "__main__":
    site = Path("src/wintrader/web/static")
    for h in pulse.STEPS:
        (site / f"studio.{h}.json").write_text(
            json.dumps(examples(h), allow_nan=False, separators=(",", ":")), encoding="utf8"
        )
