"""Point-in-time joins: attach to each decision time the latest value that was
already AVAILABLE then. This is the only sanctioned way to combine datasets."""

from __future__ import annotations

import pandas as pd


def point_in_time_join(
    decision_times: pd.DatetimeIndex,
    frame: pd.DataFrame,
    columns: list[str],
    max_age: pd.Timedelta | None = None,
    prefix: str = "",
) -> pd.DataFrame:
    """Return ``columns`` of ``frame`` as known at each decision time.

    ``frame`` follows the storage contract (``available_time`` column). A value is
    visible from its ``available_time`` onward (inclusive). With ``max_age``, a value
    whose availability is older than that becomes NaN, so a dead feed cannot keep
    feeding a stale number into the model forever.
    """
    if not decision_times.is_monotonic_increasing:
        raise ValueError("decision_times must be sorted")
    left = pd.DataFrame({"_decision": decision_times.as_unit("ns")})
    right = frame[["available_time", *columns]].copy()
    right["available_time"] = right["available_time"].dt.as_unit("ns")
    # Rows are in event order; a stable sort keeps the newest event last among rows
    # that became available at the same instant, and merge_asof picks that one.
    right = right.sort_values("available_time", kind="stable")
    merged = pd.merge_asof(
        left, right, left_on="_decision", right_on="available_time",
        direction="backward", allow_exact_matches=True, tolerance=max_age,
    )
    out = merged[columns].add_prefix(prefix)
    out.index = decision_times
    return out
