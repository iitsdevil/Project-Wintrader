"""Frozen event forecasts for one aligned 15-minute close. No training or label lookup."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from studio_history import bounds

from wintrader import breakout, focus15, moves, significant, surge

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "focus": "results/focus15/tree.txt",
    "boost": "results/breakout/models/event-15m.txt",
    "surge": "results/surge-1/15m-2026.txt",
    "levels": "results/focus15/2026.json",
    "baselines": "results/focus15/forward_thresholds.json",
}
NAMES = {
    "focus": "Focused per coin",
    "surge": "Surge-1",
    "boost": "Intrabar",
    "blend": "Previous blend",
    "moves": "Moves-2",
    "studio": "Studio frequency",
    "regime": "Regime frequency",
    "quiet": "Always quiet",
    "focus_watch": "Focused incl. watches",
    "blend_watch": "Previous incl. watches",
}


def aggregate(minute, origin):
    end = pd.Timestamp(origin, unit="s", tz="UTC")
    if origin % 900 or minute.index[-1] != end or len(minute) < 22 * 1440:
        raise ValueError("Need synchronized input through the exact origin")
    if not minute.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("Missing or repeated minutes")
    grouped = minute.resample("15min", closed="right", label="right")
    b = grouped.agg(dict(high="max", low="min", close="last", volume="sum", quote="sum", buy="sum"))
    b = b.loc[grouped.size() == 15]
    if not np.isfinite(b.to_numpy()).all() or not np.isfinite(minute.to_numpy()).all():
        raise ValueError("Nonfinite candle")
    return b


class Models:
    def __init__(self):
        self.trees = {
            key: lgb.Booster(model_file=str(ROOT / filename))
            for key, filename in ARTIFACTS.items()
            if filename.endswith(".txt")
        }
        self.levels = json.loads((ROOT / ARTIFACTS["baselines"]).read_text())
        levels = json.loads((ROOT / ARTIFACTS["levels"]).read_text())["levels"]["per_coin"]
        for pair in surge.PAIRS:
            self.levels[pair]["focus"] = levels[pair]

    def predict(self, minute, origin):
        bars = {pair: aggregate(minute[pair], origin) for pair in surge.PAIRS}
        market = pd.DataFrame({p: b.close for p, b in bars.items()})
        results = {}
        for i, (pair, b) in enumerate(bars.items()):
            x = focus15.features(b, market, minute[pair], pair, i, bounds(b))
            # 14 days plus today's score. The current observation never sets its own limit.
            x = x.tail(1345)
            if not np.isfinite(x[focus15.RISK].to_numpy()).all():
                raise ValueError("Incomplete model history")

            def score(name, features):
                return self.trees[name].predict(features, validate_features=True, num_threads=2)

            boost = score("boost", x[breakout.RISK])
            focused = 0.5 * (boost + score("focus", x[focus15.RISK]))
            old = score("surge", surge.features(b, pair).loc[x.index])
            ref = old[:, 0] + old[:, 2]
            levels = self.levels[pair]
            prior = breakout.policy(pd.Series(ref), pd.Series(boost), levels["surge"], "15m")
            new = breakout.policy(pd.Series(focused), pd.Series(focused), levels["focus"], "15m")
            m = moves.predict(b, market.BTCUSDT if i else None).loc[b.index[-1]]
            events = significant.event(b.close.loc[x.index])
            probs = dict(
                focus=focused[-1],
                surge=ref[-1],
                boost=boost[-1],
                blend=prior.blend.iloc[-1],
                moves=m.up + m.down,
                studio=events.shift().rolling(721).mean().iloc[-1],
                regime=significant.conditional(events, x.state).iloc[-1],
            )
            # Store score, decision and threshold. The previous watch tier also keeps Surge alerts.
            rows = {k: (float(v), int(v > levels[k]), levels[k]) for k, v in probs.items()}
            rows["quiet"] = (0.0, 0, 1.0)
            for name, policy in [("blend_watch", prior), ("focus_watch", new)]:
                row = policy.iloc[-1]
                rows[name] = (float(row.blend), int(row.expanded), float(row.limit))
            if any(not (0 <= p <= 1 and 0 <= t <= 1) for p, _, t in rows.values()):
                raise ValueError("Invalid probability")
            results[pair] = (float(b.close.iloc[-1]), rows)
        return results
