"""Reusable look-ahead check for any feature function."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pandas as pd


def assert_causal(
    fn: Callable[[pd.DataFrame], pd.DataFrame],
    data: pd.DataFrame,
    cut_points: Iterable[int],
    rtol: float = 1e-9,
) -> None:
    """Truncation invariance: features for rows < k must not change when rows >= k
    are removed. If they do, the feature at some row used data from its future.

    ``fn`` must return one row per input row. Raises AssertionError on a violation.
    """
    full = fn(data)
    for k in cut_points:
        truncated = fn(data.iloc[:k])
        pd.testing.assert_frame_equal(
            truncated, full.iloc[:k], check_exact=False, rtol=rtol, check_freq=False,
            obj=f"features truncated at row {k}",
        )
