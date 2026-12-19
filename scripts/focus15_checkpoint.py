"""Separate ten-minute warning experiment. Never used by origin models."""

import numpy as np
import pandas as pd

from wintrader import focus15
from wintrader.focus_review import constrained, false_limit

FIELDS = focus15.RISK + ["progress", "excursion", "span5", "rms5", "flow5", "amount5"]


def selective(d):
    """Follow-up using the broad experiment's unchanged checkpoint levels."""
    early = d[["ranges_standard", "ranges_wide"]].to_numpy()
    base = d[["focus_standard", "focus_wide"]].to_numpy()
    y = d.event.to_numpy()
    eligible = (d.focus < 0.1) & d.excursion.round(12).lt(0.005) & d.check_score.notna()
    standard = eligible & (d.check_score > d.check_limit_standard)
    wide = standard | (eligible & (d.check_score > d.check_limit_expanded))
    out = constrained(d.index, y, base, early | np.column_stack([standard, wide]))
    if (np.cumsum((out.astype(int) - base) * (y == 0)[:, None], axis=0) > 0).any():
        raise ValueError("Exceeded selective budget")
    for k, tier in enumerate(("standard", "wide")):
        d["selective_check_" + tier] = out[:, k]
        d["selective_early_" + tier] = out[:, k] & early[:, k]


def combine(d, test, cal_policy, base):
    cal = d.loc[~d.evaluation]
    early_standard = d.focus > cal.focus.quantile(0.92)
    early_wide = early_standard | (
        d.focus > d.focus.shift().rolling(1344, min_periods=120).quantile(0.84)
    )
    early = pd.DataFrame({"standard": early_standard, "expanded": early_wide})
    eligible = d.excursion.round(12).lt(0.005) & d.check_score.notna()
    flags = []
    for tier in ("standard", "expanded"):
        saved = cal.event.eq(0) & cal_policy[tier] & ~early.loc[cal.index, tier]
        valid = (~d.evaluation) & eligible & ~early[tier]
        limit = false_limit(
            d.loc[valid, "check_score"].to_numpy(), d.loc[valid, "event"].to_numpy(), int(saved.sum())
        )
        proposed = early[tier] | (eligible & (d.check_score > limit))
        flags.append(proposed.loc[test.index].to_numpy())
        test["check_limit_" + tier] = limit
    flags[1] = flags[1] | flags[0]
    y = test.event.to_numpy()
    out = constrained(test.index, y, base, np.column_stack(flags))
    initial = early.loc[test.index].to_numpy()
    if (initial & ~base).any() or (initial & ~out).any():
        raise ValueError("Future information cannot change an initial decision")
    if (np.cumsum((out.astype(int) - base) * (y == 0)[:, None], axis=0) > 0).any():
        raise ValueError("Exceeded checkpoint budget")
    if ((out & ~initial) & ~eligible.loc[test.index].to_numpy()[:, None]).any():
        raise ValueError("Move already touched or data missing")
    for k, tier in enumerate(("standard", "wide")):
        test["early_" + tier] = initial[:, k]
        test["combined_check_" + tier] = out[:, k]
