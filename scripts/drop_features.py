"""Offline features for two distinct issuance times. All indices are UTC bar closes."""

import numpy as np
import pandas as pd

from wintrader.focus_review import cross_features, minute_features
from wintrader.surge import PAIRS

MINUTE = pd.Timedelta(minutes=1)


def flow(m, index):
    # The closed candle's taker-buy base volume differs from the live quote stream.
    vol = m.volume
    delta = 2 * m.buy - vol
    normal = m.quote.rolling(60).mean().clip(lower=1)
    r = m.close.pct_change(fill_method=None)
    f = pd.DataFrame(index=index)
    for n in (1, 3, 15, 60):
        signed = delta.rolling(n).sum().reindex(index)
        f[f"taker{n}"] = signed / vol.rolling(n).sum().reindex(index).clip(lower=1e-9)
        f[f"move{n}"] = m.close.pct_change(n, fill_method=None).reindex(index)
        f[f"volume{n}"] = m.quote.rolling(n).mean().reindex(index) / normal.shift(n).reindex(index)
        f[f"impact{n}"] = f[f"move{n}"] * f[f"taker{n}"]
        f[f"force{n}"] = f[f"volume{n}"].clip(0, 30) * f[f"taker{n}"]
    f["tail60"] = r.abs().rolling(60).quantile(0.9).reindex(index)
    return f.astype("float32")


def first_minute(m, index):
    """Read only through t+1 for the original t+15 target."""
    z = m.reindex(index + MINUTE).set_axis(index)
    start = m.close.reindex(index)
    f = pd.DataFrame(index=index)
    f["step_next"] = z.close / start - 1
    f["size_next"] = f.step_next.abs()
    f["span_next"] = (z.high - z.low) / start
    f["touch_next"] = np.maximum(z.high / start - 1, 1 - z.low / start)
    f["activity_next"] = z.quote / m.quote.rolling(60).mean().reindex(index).clip(lower=1)
    f["taker_next"] = 2 * z.buy / z.volume.clip(lower=1e-9) - 1
    f["taker_next"] = f.taker_next.mask(z.volume == 0, 0.0)
    f["push_next"] = f.step_next * f.taker_next
    return f


def build(minutes, index):
    local = {p: minute_features(m, index) for p, m in minutes.items()}
    early = {p: flow(m, index) for p, m in minutes.items()}
    late = {p: first_minute(m, index) for p, m in minutes.items()}
    before = {}
    after = {}
    shocks = pd.DataFrame({p: late[p].step_next for p in PAIRS})
    tails = pd.DataFrame({p: early[p].tail60 for p in PAIRS})
    joint = ((shocks > tails).sum(axis=1) >= 2) | ((shocks < -tails).sum(axis=1) >= 2)
    shared = pd.concat([early[p].add_prefix(f"coin{i}_") for i, p in enumerate(PAIRS)], axis=1)
    recent = pd.concat([late[p].add_prefix(f"coin{i}_") for i, p in enumerate(PAIRS)], axis=1)
    for p in PAIRS:
        before[p] = pd.concat([cross_features(local, p), early[p], shared], axis=1)
        after[p] = pd.concat([late[p], recent], axis=1)
        after[p]["synchronized"] = joint
    return before, after


def eligible(late, sync):
    ok = late.notna().all(axis=1) & late.touch_next.round(12).lt(0.005)
    return ok & late.synchronized if sync else ok
