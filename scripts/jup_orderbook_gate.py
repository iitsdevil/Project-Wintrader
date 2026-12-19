"""Paired JUP confidence gate for the research-only OKX spot-book replay.

Use the runner's unchanged JUP rows (y, flat, candidate, baseline, instrument)
and full prespecified five-minute grid. Its upstream feature/target clock and
input provenance checks still apply. This helper reads no market data and
does not fit, tune, trade, or change the separate pooled primary gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CADENCE = pd.Timedelta(minutes=5)
TARGET = 0.60
LOW = 0.40
MIN_PAIRED = 0.85
MIN_CALL_SHARE = 0.10  # Already frozen by jup_orderbook_replay.py.
MIN_CALLS = 200
MIN_CALL_DAYS = 24
MIN_ACTIVE_WEEKS = 12
MIN_EFFECTIVE_WEEKS = 8
DRAWS = 10_000


def _utc(values):
    idx = pd.DatetimeIndex(values)
    if idx.tz is None or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("Origins must be sorted, unique, timezone-aware timestamps")
    return idx.tz_convert("UTC")


def _monday(idx):
    return idx.normalize() - pd.to_timedelta(idx.day_of_week, unit="D")


def _weekly(values, origins, weeks):
    return pd.DataFrame(values).groupby(_monday(origins)).sum().reindex(weeks, fill_value=0)


def _bootstrap(weeks):
    # Identical random weeks for both forecasts and all endpoints. Missing weeks stay zero.
    rng = np.random.default_rng(516)
    w = np.zeros((DRAWS, len(weeks)), dtype=float)
    for y in np.unique(weeks.year):
        mask = weeks.year == y
        n = int(mask.sum())
        w[:, mask] = rng.multinomial(n, [1 / n] * n, size=DRAWS)
    return w


def _bounds(numerator, denominator):
    if not (denominator > 0).all():
        return None
    return np.quantile(numerator / denominator, [0.025, 0.975]).tolist()


def _score_deltas(y, candidate, baseline):
    # Endpoint probabilities are valid. Clip *only* for the log floor.
    pc = np.clip(candidate, 1e-12, 1 - 1e-12)
    p0 = np.clip(baseline, 1e-12, 1 - 1e-12)
    return (
        (baseline - y) ** 2 - (candidate - y) ** 2,
        np.log(np.where(y, pc, 1 - pc)) - np.log(np.where(y, p0, 1 - p0)),
    )


def evaluate_jup_orderbook(rows: pd.DataFrame, scheduled_grid: pd.DatetimeIndex) -> dict:
    """Require one prespecified JUP candidate and one causal baseline on exact same rows.

    scheduled_grid is the runner's full planned set, not the inner join's index.
    Up is y==1. Both strict directional guesses are wrong on flat outcomes;
    proper probability scores instead follow the runner's up-vs-non-up label.
    The comparator chooses at p>=0.50 on the candidate's selected exact same origins.
    CI is an approximate shared UTC-week interval, not a live or post-selection guarantee.
    """
    grid = _utc(scheduled_grid)
    if (
        len(grid) == 0 or not (grid == grid.floor("5min")).all()
        or not (grid[1:] - grid[:-1] == CADENCE).all()
    ):
        raise ValueError("Pass the entire predeclared contiguous five-minute grid")
    required = {"y", "flat", "candidate", "baseline"}
    if not required.issubset(rows.columns):
        raise ValueError("Missing matched target or probability")
    if "instrument" in rows and not rows.instrument.eq("JUP-USDT").all():
        raise ValueError("Pass JUP-USDT rows only")
    idx = _utc(rows.index)
    if not idx.isin(grid).all():
        raise ValueError("Matched origins fall outside the predeclared grid")
    y, candidate, baseline = (rows[k].to_numpy(dtype=float) for k in ("y", "candidate", "baseline"))
    if not (
        np.isin(y, [0, 1]).all() and not rows.flat.isna().any()
        and rows.flat.isin([False, True]).all()
        and all(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() for p in (candidate, baseline))
    ):
        raise ValueError("Reject invalid or unpaired outcomes or probabilities")
    flat = rows.flat.to_numpy(dtype=bool)
    if (flat & (y != 0)).any():
        raise ValueError("Flat outcome cannot be up")
    y = y.astype(bool)
    brier, logloss = _score_deltas(y, candidate, baseline)
    pick = (candidate >= TARGET) | (candidate <= LOW)
    hit = pick & ((candidate >= 0.5) == y) & ~flat
    prior_hit = pick & ((baseline >= 0.5) == y) & ~flat
    paired, calls = len(rows), int(pick.sum())
    call_days = len(idx[pick].normalize().unique())
    weeks = pd.date_range(_monday(grid[:1])[0], _monday(grid[-1:])[0], freq="7D")
    daily = _weekly(
        dict(
            paired=np.ones(paired, dtype=int),
            calls=pick, hit=hit, prior_hit=prior_hit,
            brier=brier, logloss=logloss,
            brier_on_calls=np.where(pick, brier, 0.0),
            logloss_on_calls=np.where(pick, logloss, 0.0),
        ),
        idx,
        weeks,
    )
    w_calls = daily.calls.to_numpy(dtype=float)
    active = int((w_calls > 0).sum())
    effective = float(calls**2 / (w_calls @ w_calls)) if calls else 0.0
    result = dict(
        status="insufficient_coverage_or_support",
        scheduled=len(grid), paired=paired, matched_coverage=paired / len(grid),
        calls=calls, call_coverage=calls / len(grid), call_days=call_days,
        active_weeks=active, effective_weeks=effective, flats_on_calls=int((pick & flat).sum()),
        hits=int(hit.sum()), baseline_hits_same_calls=int(prior_hit.sum()),
        accuracy=None, baseline_accuracy_same_calls=None, accuracy_ci95=None,
        advantage_ci95=None,
        brier_gain_all=float(brier.mean()) if paired else None,
        logloss_gain_all=float(logloss.mean()) if paired else None,
        brier_gain_all_ci95=None, logloss_gain_all_ci95=None,
        brier_gain_same_calls=None, logloss_gain_same_calls=None,
        brier_gain_same_calls_ci95=None, logloss_gain_same_calls_ci95=None,
    )
    if not (
        paired >= MIN_PAIRED * len(grid) and calls >= MIN_CALL_SHARE * len(grid)
        and calls >= MIN_CALLS and call_days >= MIN_CALL_DAYS
        and active >= MIN_ACTIVE_WEEKS and effective >= MIN_EFFECTIVE_WEEKS
    ):
        return result

    cols = list(daily)
    simulated = _bootstrap(weeks) @ daily.to_numpy(dtype=float)
    boot = dict(zip(cols, simulated.T, strict=True))
    hit_ci = _bounds(boot["hit"], boot["calls"])
    advantage = _bounds(boot["hit"] - boot["prior_hit"], boot["calls"])
    brier_ci = _bounds(boot["brier"], boot["paired"])
    log_ci = _bounds(boot["logloss"], boot["paired"])
    selected_brier_ci = _bounds(boot["brier_on_calls"], boot["calls"])
    selected_log_ci = _bounds(boot["logloss_on_calls"], boot["calls"])
    if (
        any(x is None for x in (hit_ci, advantage, brier_ci, log_ci, selected_brier_ci,
                                selected_log_ci))
        or hit_ci[1] - hit_ci[0] < 1e-12
    ):
        result["status"] = "insufficient_block_support"
        return result
    gates = dict(
        lower_accuracy_at_least_60_percent=hit_ci[0] >= TARGET,
        lower_advantage_over_same_calls_baseline_positive=advantage[0] > 0,
        all_paired_brier_and_logloss_lower_gain_positive=brier_ci[0] > 0 and log_ci[0] > 0,
        same_calls_brier_and_logloss_lower_gain_positive=(
            selected_brier_ci[0] > 0 and selected_log_ci[0] > 0
        ),
    )
    result.update(
        status="passes_historical_jup_gate" if all(gates.values()) else "does_not_pass_jup_gate",
        accuracy=float(hit.sum() / calls),
        baseline_accuracy_same_calls=float(prior_hit.sum() / calls),
        accuracy_ci95=hit_ci, advantage_ci95=advantage, gates=gates,
        brier_gain_all_ci95=brier_ci, logloss_gain_all_ci95=log_ci,
        brier_gain_same_calls_ci95=selected_brier_ci, logloss_gain_same_calls_ci95=selected_log_ci,
        brier_gain_same_calls=float(brier[pick].mean()),
        logloss_gain_same_calls=float(logloss[pick].mean()),
    )
    return result
