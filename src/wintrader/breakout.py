"""Desktop research for close-to-close alerts. No order or live ledger access."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader import pulse, significant

SIDE = [
    "distance",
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
]
EXTRA = [
    "realized",
    "peak",
    "end_vol",
    "end_size",
    "volume_share",
    "recent_peak",
    "m5",
    "m30",
    "h1",
    "h6",
    "near_hour",
    "near_quarter",
    "quarter",
    "dow",
    "span_peak",
    "vol_day",
    "short_long",
    "last_spike",
    "median_size",
]
RISK = significant.MODELS["combined"] + EXTRA


def inputs(
    b: pd.DataFrame,
    market: pd.DataFrame,
    minute: pd.DataFrame,
    pair: str,
    coin: int,
    h: str,
    bands: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All frames are indexed by UTC close. A minute at t belongs to the bar ending at t."""
    c = b.close
    r = c.pct_change(fill_method=None)
    m = pulse.STEPS[h] // 60
    if not b.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=m)).all():
        raise ValueError("Explicit gaps required")
    if not minute.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("Minute grid missing")
    f = significant.features(b, market, pair, coin)
    small = minute.close.pct_change(fill_method=None)
    size = small.abs()
    sq = small**2
    end = max(1, m // 4)
    f["realized"] = np.sqrt(sq.rolling(m).sum()).reindex(c.index)
    f["peak"] = size.rolling(m).max().reindex(c.index)
    f["end_vol"] = np.sqrt(sq.rolling(end).sum()).reindex(c.index)
    f["end_size"] = size.reindex(c.index)
    f["volume_share"] = minute.volume.rolling(end).sum().reindex(c.index) / b.volume.clip(lower=1e-9)
    f["recent_peak"] = size.rolling(30).max().reindex(c.index)
    for key, n in (("m5", 5), ("m30", 30), ("h1", 60), ("h6", 360)):
        f[key] = np.sqrt(sq.rolling(n).sum()).reindex(c.index)
    f["near_hour"] = c.index.minute == 0
    f["near_quarter"] = c.index.minute % 15 == 0
    f["quarter"] = c.index.minute // 15
    f["dow"] = c.index.day_of_week
    f["span_peak"] = f.span.rolling(12).max()
    f["vol_day"] = r.abs().rolling(1440 // m).mean()
    f["short_long"] = f.vol4 / f.vol192.clip(lower=1e-8)
    f["last_spike"] = r.abs().rolling(12).max()
    f["median_size"] = r.abs().rolling(48).median()
    if bands is not None:
        width = (bands.high - bands.low).clip(lower=1e-9)
        f["distance"] = (2 * c - bands.high - bands.low) / width
        norm = f.vol48.clip(lower=1e-8)
        for n in (1, 4, 12):
            f[f"step{n}"] = r.rolling(n).sum() / (norm * np.sqrt(n))
        f["location"] = (2 * c - b.high - b.low) / (b.high - b.low).clip(lower=1e-9)
        f["flow"] = 2 * b.buy / b.volume.replace(0, np.nan).fillna(1) - 1
        f.loc[b.volume == 0, "flow"] = 0
        f["flow4"] = f.flow.rolling(4).mean()
        peers = market.drop(columns=pair).pct_change(fill_method=None)
        mean = peers.mean(axis=1, skipna=False).reindex(c.index)
        f["other1"] = mean / norm
        f["other4"] = mean.rolling(4).sum() / (2 * norm)
        f["relative"] = f.step1 - f.other1
        f["drift"] = r.rolling(48).mean() / norm
        f["wick"] = f.location * f.span / norm
        f["final_minute"] = small.reindex(c.index) / norm
        f[SIDE] = f[SIDE].clip(-8, 8)
    return f.astype("float32")


def direction(x: pd.DataFrame, model: dict) -> np.ndarray:
    """Return P(upper | outside). Coefficients include the training standardization."""
    z = x[SIDE].to_numpy(dtype=float) @ np.asarray(model["weights"]) + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def forecast_parts(outside: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Joint next-close probabilities in lower, inside, upper order."""
    return np.column_stack((outside * (1 - upper), 1 - outside, outside * upper))


def policy(reference: pd.Series, boost: pd.Series, threshold: float, h: str) -> pd.DataFrame:
    """Per coin, oldest first. Never remove a standard alert."""
    if (
        not reference.index.equals(boost.index)
        or not reference.index.is_monotonic_increasing
        or not reference.index.is_unique
    ):
        raise ValueError("Need matched ordered unique scores")
    window = max(120, min(4032, 14 * 86400 // pulse.STEPS[h]))
    blend = (reference + boost) * 0.5
    limit = blend.shift().rolling(window, min_periods=120).quantile(0.8)
    standard = reference > threshold
    return pd.DataFrame(
        dict(blend=blend, limit=limit, standard=standard, expanded=standard | (blend > limit))
    )


def budget(scores: np.ndarray, percent: int) -> np.ndarray:
    """Retrospective rank diagnostic. Split the last slots evenly across ties."""
    n = max(1, len(scores) * percent // 100)
    threshold = np.partition(scores, -n)[-n]
    above = scores > threshold
    tied = scores == threshold
    return above.astype(float) + tied * ((n - above.sum()) / tied.sum())
