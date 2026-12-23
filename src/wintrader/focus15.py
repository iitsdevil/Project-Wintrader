"""15-minute desktop candidates. Only settled candles are used at each origin."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from wintrader import breakout

EXTRA = [
    "tail_rate",
    "scaled_tail",
    "relative_size",
    "vol_floor",
    "clock_vol",
    "day_vol",
    "peer_now",
    "peer_fast",
    "peer_slow",
    "peer_turn",
    "shock_count",
    "buy_change",
    "path",
    "minute_tail",
    "minute_trend",
    "minute_cost",
    "late_share",
    "max_activity",
    "trend_to_span",
    "activity_z",
    "last_minute_activity",
]
RISK = breakout.RISK + EXTRA
SIGNED = [
    "distance",
    "asymmetry",
    "skew",
    "step1",
    "step4",
    "step12",
    "location",
    "flow",
    "flow4",
    "other1",
    "other4",
    "relative",
    "drift",
    "wick",
    "final_minute",
    "last3",
    "previous",
    "last_flow",
    "turn",
    "stretch",
    "fast_reversal",
    "slow_reversal",
    "pressure_gap",
    "shock_reversal",
    "micro_gap",
    "edge_scale",
]


def features(
    b: pd.DataFrame,
    market: pd.DataFrame,
    minute: pd.DataFrame,
    pair: str,
    coin: int,
    band: pd.DataFrame,
) -> pd.DataFrame:
    f = breakout.inputs(b, market, minute, pair, coin, "15m", band)
    r = b.close.pct_change(fill_method=None)
    norm = f.vol48.clip(lower=1e-8)
    scale = (f.vol4 * 0.25 + f.vol12 * 0.35 + norm * 0.4).clip(lower=1e-8)
    a = r.abs()
    f["tail_rate"] = a.ge(0.005).where(a.notna()).rolling(96).mean()
    f["scaled_tail"] = (a / scale.shift()).rolling(192).quantile(0.9) * scale
    f["relative_size"] = 0.005 / scale
    f["vol_floor"] = a.rolling(24).median()
    f["clock_vol"] = a.groupby([a.index.hour, a.index.minute]).transform(
        lambda z: z.rolling(21, min_periods=5).mean().shift()
    )
    f["day_vol"] = a.rolling(96 * 7).mean()
    peers = market.drop(columns=pair).pct_change(fill_method=None).abs().mean(axis=1, skipna=False)
    f["peer_now"] = peers
    f["peer_fast"] = peers.rolling(4).mean()
    f["peer_slow"] = peers.rolling(96).mean()
    f["peer_turn"] = f.peer_fast / f.peer_slow.clip(lower=1e-8)
    f["shock_count"] = (a > norm.shift() * 2).rolling(12).sum()
    f["buy_change"] = f.flow.diff().abs()
    mr = minute.close.pct_change(fill_method=None)
    v = minute.volume
    f["path"] = mr.abs().rolling(15).sum().reindex(b.index)
    f["minute_tail"] = mr.abs().rolling(180).quantile(0.95).reindex(b.index)
    f["minute_trend"] = mr.rolling(3).sum().abs().reindex(b.index)
    f["minute_cost"] = (mr.abs() / (1 + minute.quote)).rolling(15).sum().reindex(b.index)
    f["late_share"] = (f.end_vol / f.realized.clip(lower=1e-8)).clip(0, 1)
    f["max_activity"] = v.rolling(15).max().reindex(b.index) / b.volume.clip(lower=1e-8)
    f["trend_to_span"] = a / f.span.clip(lower=1e-8)
    f["activity_z"] = b.quote / b.quote.rolling(96).median().clip(lower=1e-8)
    f["last_minute_activity"] = v.reindex(b.index) / b.volume.clip(lower=1e-8)
    f["asymmetry"] = (2 * b.close - band.high - band.low) / b.close / norm
    f["skew"] = r.rolling(96).skew().fillna(0.0)
    f["last3"] = mr.rolling(3).sum().reindex(b.index) / norm
    f["previous"] = f.step1.shift()
    f["last_flow"] = (2 * minute.buy / v.clip(lower=1e-8) - 1).where(v > 0, 0).reindex(b.index)
    f["turn"] = f.step1 * f.peer_turn
    f["stretch"] = f.distance * norm / scale
    f["fast_reversal"] = f.step1 * (f.vol4 / norm).clip(0, 3)
    f["slow_reversal"] = f.step4 * f.distance.abs()
    f["pressure_gap"] = f.flow * f.activity.clip(0, 3)
    f["shock_reversal"] = f.step1 * f.step1.abs()
    f["micro_gap"] = f.final_minute * f.last_minute_activity
    f["edge_scale"] = 0.0
    f[SIGNED] = f[SIGNED].clip(-6, 6)
    return f.astype("float32")


def cutoff(scores: np.ndarray, events: np.ndarray, hits: int) -> float:
    """Highest inclusive threshold meeting a calibration hit target, retaining ties."""
    if not np.isfinite(scores).all() or not np.isin(events, [0, 1]).all():
        raise ValueError("Invalid calibration rows")
    positives = scores[events == 1]
    if not 0 <= hits <= len(positives):
        raise ValueError("Invalid hit target")
    if not hits:
        return 2.0
    return float(np.partition(positives, -hits)[-hits])


def direction_fit(train: pd.DataFrame, multi: bool) -> dict:
    """Use actual band edges at 1.0 and auxiliary widths only during training."""
    designs = []
    labels = []
    weights = []
    for width, weight in (
        [(0.35, 0.18), (0.65, 0.35), (1.0, 1.0), (1.25, 0.4)] if multi else [(1.0, 1.0)]
    ):
        chosen = train.loc[
            (train.future_return > train.up_edge * width)
            | (train.future_return < train.down_edge * width)
        ]
        x = chosen[SIGNED].astype(float).copy()
        x["edge_scale"] = x.distance * (width - 1)
        designs.append(x)
        labels.append((chosen.future_return > chosen.up_edge * width).to_numpy())
        weights.append(np.full(len(x), weight))
    design = pd.concat(designs)
    scale = StandardScaler(with_mean=False).fit(design)
    clf = LogisticRegression(C=0.002, fit_intercept=False, max_iter=500)
    clf.fit(scale.transform(design), np.concatenate(labels), sample_weight=np.concatenate(weights))
    coef = clf.coef_[0] / scale.scale_
    coef[SIGNED.index("edge_scale")] = 0.0
    return dict(
        features=SIGNED,
        weights=coef.tolist(),
        shrink=0.75 if multi else 1.0,
        training_rows=len(design),
    )


def direction(x: pd.DataFrame, fit: dict) -> np.ndarray:
    z = x[fit["features"]].to_numpy(dtype=float) @ np.asarray(fit["weights"])
    return 0.5 + 0.5 * fit["shrink"] * np.tanh(0.5 * z)
