"""Frozen 2026 range and focused models. Both challengers start with zero allowance."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from focus15_live_models import Models, aggregate
from shadow_stream import adjusted
from studio_history import bounds

from wintrader import breakout, focus15
from wintrader.focus_review import cross_features, minute_features
from wintrader.surge import PAIRS

ART = Path(__file__).resolve().parents[1] / "results/focus15-shadow"
MODELS = ("focus", "range", "pressure")
TIERS = ("", "_watch")
NAMES = {name + t: name + t for name in MODELS for t in TIERS}


def credits(db, origin):
    """Reserve immediately. Only release savings two slots later on settled outcomes."""
    rows = db.execute(
        """
      SELECT a.pair,a.model,sum(CASE
        WHEN a.origin<=?-1800 AND o.event IS NOT NULL THEN (b.alert-a.alert)*(1-o.event)
        WHEN a.alert>b.alert THEN -1 ELSE 0 END)
      FROM issued a JOIN issued b ON a.origin=b.origin AND a.pair=b.pair
        AND b.model=CASE WHEN a.model LIKE '%watch' THEN 'focus_watch' ELSE 'focus' END
      LEFT JOIN outcomes o ON o.origin=a.origin AND o.pair=a.pair
      WHERE a.origin<? AND a.model NOT LIKE 'focus%' GROUP BY a.pair,a.model""",
        (origin, origin),
    )
    data = {(p, m): k for p, m, k in rows}
    if any(k < 0 for k in data.values()):
        raise RuntimeError("Invalid false alarm balance")
    return data


def decide(pair, raw, balance):
    base = raw["focus"]
    rows = {}
    for model in MODELS:
        score, standard, watch = raw[model]
        wide = score > min(standard, watch) and (
            base[0] > min(base[1:]) or balance.get((pair, model + "_watch"), 0) > 0
        )
        main = wide and score > standard and (base[0] > base[1] or balance.get((pair, model), 0) > 0)
        rows[model] = (float(score), int(main), float(standard))
        rows[model + "_watch"] = (float(score), int(wide), float(watch))
    return rows


class Candidates:
    def __init__(self):
        self.old = Models()
        self.new = lgb.Booster(model_file=str(ART / "ranges.txt"))
        self.levels = json.loads((ART / "levels.json").read_text())

    def predict(self, minute, origin, signals, balance):
        bars = {p: aggregate(minute[p], origin) for p in PAIRS}
        market = pd.DataFrame({p: b.close for p, b in bars.items()})
        local = {p: minute_features(minute[p], b.index[-1345:]) for p, b in bars.items()}
        result = {}
        for i, (pair, b) in enumerate(bars.items()):
            x = focus15.features(b, market, minute[pair], pair, i, bounds(b)).tail(1345)
            z = x.join(cross_features(local, pair))

            def infer(tree, cols, z=z):
                features = z[cols]
                if len(features) != 1345 or not np.isfinite(features.to_numpy()).all():
                    raise ValueError("Incomplete features")
                return tree.predict(features, validate_features=True, num_threads=2)

            focused = 0.5 * (
                infer(self.old.trees["boost"], breakout.RISK)
                + infer(self.old.trees["focus"], focus15.RISK)
            )
            ranges = 0.5 * (focused + infer(self.new, self.new.feature_name()))
            cutoff = float(np.quantile(ranges[:-1], 0.8))
            raw = dict(
                focus=(focused[-1], self.old.levels[pair]["focus"], np.quantile(focused[:-1], 0.8)),
                range=(ranges[-1], self.levels[pair], cutoff),
                pressure=(adjusted(ranges[-1], signals[pair]), self.levels[pair], cutoff),
            )
            result[pair] = (float(b.close.iat[-1]), decide(pair, raw, balance))
        return result
