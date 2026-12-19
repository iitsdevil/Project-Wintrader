"""Retrospective JUP confidence and selectivity audit. Reuses saved forecasts only.

From checkout with WinTrader's existing environment:
    python scripts/jup_confidence_audit.py

The fixed family is 15 existing configurations: all archived ridge calls, the old
surge alert mask, and the old high-score surge alert mask at five horizons. No new
fit, threshold search, trading, live rows, or locked rows. Reported familywise
bounds apply to these 15, not to prior model searches or unknown future regimes.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from direction_audit import GATE, LOCK, ROOT, checked_rows

from wintrader.config import load_config
from wintrader.holdout import holdout_start

START = pd.Timestamp("2025-01-01", tz="UTC")
PAIR = "JUPUSDT"
HORIZONS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
MODES = ("all", "surge_alert", "surge_selective")
FAMILY = len(HORIZONS) * len(MODES)
RESAMPLES = 24_000
MIN_CALLS = 200
MIN_COVERAGE = 0.05
MIN_DAYS = 24
MIN_WEEKS = 12
MIN_EFFECTIVE_WEEKS = 8
TARGET = 0.60


def eligible_masks(frame):
    alert = frame.watch != 1
    return {
        "all": frame.score.notna(),
        "surge_alert": alert,
        "surge_selective": alert & (frame.score.abs() > GATE),
    }


def load_pair(h, cfg):
    # checked_rows validates timestamp metadata BEFORE reading labels, the
    # pre-lock origin/target windows, alignment, uniqueness and values.
    path = ROOT / "reports/direction" / f"scored-{PAIR}-{h}.parquet"
    f = checked_rows(path, h, cfg)
    cut = min(LOCK, holdout_start(cfg))
    if f.index.min() < START or f.target.max() >= cut:
        raise ValueError("Unexpected JUP development window")
    base = pd.read_parquet(path, columns=["origin", "up", "down"])
    if "origin" in base:
        base = base.set_index("origin")
    if (
        not base.index.equals(f.index) or not np.isfinite(base.to_numpy()).all()
        or ((base.to_numpy() < 0) | (base.to_numpy() > 1)).any()
    ):
        raise ValueError("Invalid archived comparison probabilities")
    return f.join(base)


def paired(frame, mask):
    f = frame.loc[mask]
    actual = np.sign(f.ret.to_numpy())
    side = np.where(f.score.to_numpy() > 0, 1, -1)
    old = np.where(f.up.to_numpy() > f.down.to_numpy(), 1, -1)
    return pd.DataFrame(
        dict(calls=1, hits=side == actual, base_hits=old == actual, flats=actual == 0),
        index=f.index,
    )


def weekly(frame, grid):
    monday = frame.index.normalize() - pd.to_timedelta(frame.index.day_of_week, unit="D")
    return frame.groupby(monday).sum().reindex(grid, fill_value=0).to_numpy(dtype=float)


def shared_draws(grid, draws=RESAMPLES):
    """Whole UTC weeks; one drawing scheme for every overlapping horizon."""
    rng = np.random.default_rng(4187)
    result = np.zeros((draws, len(grid)), dtype=float)
    # Keep year mix stable; week is assigned to the year of its Monday.
    for year in np.unique(grid.year):
        mask = grid.year == year
        size = int(mask.sum())
        result[:, mask] = rng.multinomial(size, [1.0 / size] * size, size=draws)
    return result


def uncertainty(weeks, draws, family=FAMILY):
    total = weeks.sum(axis=0)
    calls, hits, old_hits, _ = total
    n = weeks[:, 0]
    active = int((n > 0).sum())
    kish = float(calls**2 / np.dot(n, n)) if calls else 0.0
    out = dict(
        active_weeks=active, effective_weeks=kish, effective_calls=None,
        nominal_ci95=None, familywise_ci95=None, paired_gain_ci95=None,
    )
    if not calls or active < 2:
        return out
    hit = hits / calls
    residual = weeks[:, 1] - hit * n
    variance = active / (active - 1) * np.dot(residual, residual) / calls**2
    if 0 < hit < 1 and variance > 0:
        # Approximate Bernoulli-equivalent count, not a literal sample or a certification.
        out["effective_calls"] = float(min(calls, hit * (1 - hit) / variance))
    if active < MIN_WEEKS or kish < MIN_EFFECTIVE_WEEKS or out["effective_calls"] is None:
        return out
    simulated = draws @ weeks
    if (simulated[:, 0] <= 0).any():
        return out
    rate = simulated[:, 1] / simulated[:, 0]
    gain = (simulated[:, 1] - simulated[:, 2]) / simulated[:, 0]
    if np.ptp(rate) <= 1e-12:
        return out
    alpha = 0.05 / (2 * family)
    out.update(
        nominal_ci95=np.quantile(rate, [0.025, 0.975]).tolist(),
        familywise_ci95=np.quantile(rate, [alpha, 1 - alpha]).tolist(),
        paired_gain_ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
    )
    return out


def evaluate(picks, weeks, draws, observed, scheduled):
    if not 0 <= observed <= scheduled or len(picks) > observed:
        raise ValueError("Inconsistent opportunity counts")
    n = len(picks)
    days = int(picks.index.normalize().nunique())
    rate = float(picks.hits.mean()) if n else None
    cover = n / scheduled
    out = dict(
        observed=observed, scheduled=scheduled, missing=scheduled-observed,
        calls=n, hits=int(picks.hits.sum()), accuracy=rate, coverage=cover, call_days=days,
        comparison_hits=int(picks.base_hits.sum()),
        flats_on_calls=int(picks.flats.sum()),
        up_down_coinflip_expectation=(1 - float(picks.flats.mean())) / 2 if n else None,
    ) | uncertainty(weeks, draws)
    sufficient = (
        n >= MIN_CALLS and cover >= MIN_COVERAGE and days >= MIN_DAYS
        and out["active_weeks"] >= MIN_WEEKS and out["effective_weeks"] >= MIN_EFFECTIVE_WEEKS
        and out["familywise_ci95"] is not None
    )
    out["status"] = (
        "insufficient_coverage_or_support" if not sufficient
        else "clears_retrospective_screen" if out["familywise_ci95"][0] >= TARGET
        else "does_not_clear_60_percent_screen"
    )
    return out


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    cut = min(LOCK, holdout_start(cfg))
    if cut <= START:
        raise ValueError("No permitted JUP replay interval")
    last_origin = cut - pd.Timedelta(seconds=min(HORIZONS.values()) + 1)
    first_week = START - pd.Timedelta(days=START.day_of_week)
    last_week = last_origin.normalize() - pd.Timedelta(days=last_origin.day_of_week)
    grid = pd.date_range(first_week, last_week, freq="7D")
    w = shared_draws(grid)
    table = {}
    for h, step in HORIZONS.items():
        f = load_pair(h, cfg)
        # Origins are exact exchange-grid closes; target strictly before cut.
        duration = (cut - START).total_seconds()
        scheduled = math.ceil(duration / step) - 1
        for mode, mask in eligible_masks(f).items():
            p = paired(f, mask)
            table[f"{h} {mode}"] = evaluate(p, weekly(p, grid), w, len(f), scheduled)
    print(json.dumps(dict(
        interval_rule="Percentile UTC-week block bootstrap, 24,000 draws, by-year strata",
        familywise_scope=f"Bonferroni across {FAMILY} pre-existing comparisons only",
        warning="Descriptive previously inspected development data; no prospective claim.",
        n_scheduled_weeks=len(grid),
        cells=table,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
