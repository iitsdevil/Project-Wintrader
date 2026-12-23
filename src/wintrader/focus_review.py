"""Offline 15m ranking features and a per-coin limit on cumulative false alarms."""

import numpy as np
import pandas as pd


def minute_features(m: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Closed minutes only. Missing observations stay missing for the tree."""
    if not m.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("Expected a regular minute grid")
    f = pd.DataFrame(index=index)
    span = (m.high - m.low) / m.close
    for n in (3, 15, 60, 240):
        f[f"range_rms{n}"] = np.sqrt(span.pow(2).rolling(n).mean().reindex(index))
    f["range_jump"] = f.range_rms3 / f.range_rms60.clip(lower=1e-9)
    f["range_floor"] = span.rolling(60).median().reindex(index)
    f["burst"] = m.quote.rolling(3).mean().reindex(index) / m.quote.rolling(60).mean().reindex(
        index
    ).clip(lower=1)
    f["last_pressure"] = (2 * m.buy - m.volume).rolling(3).sum().reindex(index).abs() / (
        m.volume.rolling(3).sum().reindex(index).clip(lower=1e-9)
    )
    f["impulse"] = m.close.pct_change(3, fill_method=None).abs().reindex(index)
    return f


def cross_features(local: dict[str, pd.DataFrame], pair: str) -> pd.DataFrame:
    f = local[pair].copy()
    for name in ("range_rms3", "range_rms15", "range_rms60", "range_jump", "burst", "impulse"):
        peers = pd.DataFrame({p: x[name] for p, x in local.items() if p != pair})
        f["others_" + name] = peers.mean(axis=1, skipna=False)
        f["btc_" + name] = local["BTCUSDT"][name]
    for city, zone in [("ny", "America/New_York"), ("london", "Europe/London")]:
        t = f.index.tz_convert(zone)
        f[city + "_slot"] = t.hour * 4 + t.minute // 15
        f[city + "_weekday_slot"] = np.where(t.day_of_week < 5, f[city + "_slot"], -1)
    return f.astype("float32")


def checkpoint(m: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Inputs available five minutes AFTER origin, still predicting the original close."""
    dt = pd.Timedelta(minutes=5)
    if not m.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("Expected a regular minute grid")

    def at_five(values):
        return values.reindex(index + dt).set_axis(index)

    start = m.close.reindex(index)
    high = at_five(m.high.rolling(5).max())
    low = at_five(m.low.rolling(5).min())
    last = at_five(m.close)
    f = pd.DataFrame(index=index)
    f["progress"] = (last / start - 1).abs()
    f["excursion"] = np.maximum(high / start - 1, 1 - low / start)
    f["span5"] = (high - low) / start
    f["rms5"] = at_five(m.close.pct_change(fill_method=None).pow(2).rolling(5).sum()).pow(0.5)
    f["flow5"] = at_five(
        (2 * m.buy - m.volume).rolling(5).sum().abs() / m.volume.rolling(5).sum().clip(lower=1e-9)
    )
    f["amount5"] = at_five(m.quote.rolling(5).sum()) / (1 + m.quote.rolling(15).sum().reindex(index))
    return f


def false_limit(scores: np.ndarray, event: np.ndarray, budget: int) -> float:
    """Strict > limit. Ties that would exceed the calibration budget stay out."""
    if (
        scores.shape != event.shape
        or not np.isfinite(scores).all()
        or not np.isin(event, [0, 1]).all()
    ):
        raise ValueError("Invalid calibration data")
    quiet = np.sort(scores[event == 0])[::-1]
    if not 0 <= budget <= len(quiet) or not len(quiet):
        raise ValueError("Invalid false count")
    if budget == len(quiet):
        return -np.inf
    return float(quiet[budget])


def constrained(
    index: pd.DatetimeIndex,
    event: np.ndarray,
    baseline: np.ndarray,
    proposed: np.ndarray,
    *,
    feedback: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Columns are standard and inclusive watches, one ordered coin and fold.

    Reserve one unit immediately for each extra alert. At the second subsequent
    origin, refund hits and credit skipped false alerts. This leaves a full
    interval after settlement and never borrows across coins, tiers or folds.
    """
    n = len(index)
    step = pd.Timedelta(minutes=15)
    if not index.to_series().diff().iloc[1:].ge(step).all():
        raise ValueError("Overlapping origins")
    if event.shape != (n,) or not np.isin(event, [0, 1]).all():
        raise ValueError("Expected binary outcomes")
    for a in (baseline, proposed):
        if a.shape != (n, 2) or a.dtype != bool or (a[:, 0] & ~a[:, 1]).any():
            raise ValueError("Expected nested alerts")
    if feedback is not None:
        scores, levels = feedback
        if (
            scores.shape != (n,)
            or levels.shape != (2,)
            or not (np.isfinite(scores).all() and np.isfinite(levels).all())
        ):
            raise ValueError("Invalid feedback inputs")
    out = np.zeros_like(baseline)
    credit = [0, 0]
    for i in range(n):
        j = i - 2
        for k in (0, 1):
            if j >= 0:
                if out[j, k] and not baseline[j, k] and event[j]:
                    credit[k] += 1
                if baseline[j, k] and not out[j, k] and not event[j]:
                    credit[k] += 1
        standard, wide = proposed[i]
        if feedback is not None:
            standard = scores[i] > levels[0] * max(0.8, 1.2 - 0.2 * credit[0] / 10)
            wide = standard or scores[i] > levels[1] * max(0.8, 1.2 - 0.2 * credit[1] / 30)
        out[i, 1] = wide and (baseline[i, 1] or credit[1] > 0)
        out[i, 0] = out[i, 1] and standard and (baseline[i, 0] or credit[0] > 0)
        for k in (0, 1):
            if out[i, k] and not baseline[i, k]:
                credit[k] -= 1
    return out
