"""Fixed 60% selected-direction diagnostic on archived pre-lock ridge scores.

Run with the project Python from the checkout:
    python scripts/pooled_calibration_60.py

One candidate, fixed before looking at results. No live/locked inputs, writes, trading,
hyperparameter sweep, or model promotions. Development replay is not final validation.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from direction_audit import FIRST_TEST, PAIRS, ROOT, checked_rows

from wintrader.config import load_config

HORIZONS = ("5m", "15m", "1h")
COLS = [
    "calls", "hits", "raw_hits", "prior_hits", "flat_calls", "rows",
    "sq", "sq_prior", "log", "log_prior",
]
COVERAGE = 0.05
CONFIDENCE = 0.60
REG = 0.01


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit(past):
    """One intercept and slope, positive penalty on standardized score only."""
    if past.empty:
        raise ValueError("Missing prior calibration sample")
    y = past.ret.gt(0).to_numpy(dtype=float)
    x = past.score.to_numpy(dtype=float)
    group_sizes = past.groupby("pair").score.transform("size").to_numpy(dtype=float)
    w = 1.0 / group_sizes
    w /= w.sum()
    prior = (len(y) * np.dot(w, y) + 0.5) / (len(y) + 1)
    if not (0 < np.dot(w, y) < 1):
        return prior, (0.0, 1.0, np.log(prior / (1 - prior)), 0.0)
    center = np.dot(w, x)
    scale = max(np.sqrt(np.dot(w, (x - center) ** 2)), 1e-12)
    x = (x - center) / scale
    a, b = np.log(prior / (1 - prior)), 0.0
    for _ in range(50):
        p = sigmoid(a + b * x)
        error = w * (p - y)
        u = w * p * (1 - p)
        da, db = np.linalg.solve(
            [[u.sum(), np.dot(u, x)], [np.dot(u, x), np.dot(u, x * x) + REG]],
            [error.sum(), np.dot(error, x) + REG * b],
        )
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-10:
            return prior, (center, scale, a, b)
    raise ValueError("Calibration did not converge")


def forecasts(frame):
    """Annual outer folds, fit on strictly prior-year resolved OOF observations."""
    for year in sorted(set(frame.index.year)):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        if start < FIRST_TEST:
            continue
        prior, (center, scale, a, b) = fit(
            frame[(frame.index >= start - pd.DateOffset(years=1)) & (frame.target < start)]
        )
        test = frame[frame.index.year == year]
        p = sigmoid(a + b * ((test.score.to_numpy() - center) / scale))
        yield year, test, p, prior


def losses(test, p, prior):
    r = test.ret.to_numpy()
    y = r > 0
    actual = np.sign(r)
    pick = np.where(p >= CONFIDENCE, 1, np.where(p <= 0.40, -1, 0))
    chose = pick != 0
    raw = np.where(test.score.to_numpy() > 0, 1, -1)
    prior_side = 1 if prior > 0.5 else -1
    return pd.DataFrame(
        dict(
            pair=test.pair.to_numpy(), h=test.h.to_numpy(), calls=chose,
            hits=chose & (pick == actual),
            raw_hits=chose & (raw == actual),
            prior_hits=chose & (prior_side == actual),
            flat_calls=chose & (actual == 0), rows=1,
            sq=(p - y) ** 2, sq_prior=(prior - y) ** 2,
            log=-np.log(np.where(y, p, 1 - p)),
            log_prior=-np.log(np.where(y, prior, 1 - prior)),
        ),
        index=test.index,
    )


def counts(frame):
    f = frame[COLS].sum()
    n, rows = int(f.calls), int(f.rows)
    return dict(
        rows=rows, calls=n, hits=int(f.hits), raw_hits=int(f.raw_hits),
        prior_hits=int(f.prior_hits), flats_on_calls=int(f.flat_calls),
        coverage=n / rows, accuracy=float(f.hits / n) if n else None,
        call_days=frame.index[frame.calls.astype(bool)].normalize().nunique(),
        brier=float(f.sq / rows), prior_brier=float(f.sq_prior / rows),
        logloss=float(f.log / rows), prior_logloss=float(f.log_prior / rows),
    )


def intervals(weekly, cells, pool):
    """Resample calendar weeks jointly across assets. Keep years stratified."""
    rng = np.random.default_rng(193)
    whole = np.zeros((4000, len(cells), len(COLS)), dtype=float)
    for part in pool:
        weeks = sorted(part)
        grid = pd.MultiIndex.from_tuples(
            [(w, pair, h) for w in weeks for pair, h in cells]
        )
        x = weekly.reindex(grid).fillna(0).to_numpy().reshape(len(weeks), len(cells), len(COLS))
        w = rng.multinomial(len(weeks), [1.0 / len(weeks)] * len(weeks), size=4000)
        whole += np.einsum("bw,wcm->bcm", w, x)
    rows = whole[:, :, COLS.index("rows")]
    if (rows == 0).any():
        raise ValueError("Insufficient bootstrap support for proper scores")
    brier_gain = ((whole[:, :, 7] - whole[:, :, 6]) / rows).mean(axis=1)
    log_gain = ((whole[:, :, 9] - whole[:, :, 8]) / rows).mean(axis=1)
    calls = whole[:, :, 0]
    output = dict(
        brier_gain_ci95=np.quantile(brier_gain, [0.025, 0.975]).tolist(),
        log_gain_ci95=np.quantile(log_gain, [0.025, 0.975]).tolist(),
    )
    if not (calls == 0).any():
        output.update(
            macro_hit_ci95=np.quantile(
                (whole[:, :, 1] / calls).mean(axis=1), [0.025, 0.975]
            ).tolist(),
            macro_gain_vs_raw_ci95=np.quantile(
                ((whole[:, :, 1] - whole[:, :, 2]) / calls).mean(axis=1), [0.025, 0.975]
            ).tolist(),
        )
    # Micro CI is descriptive only; short bars dominate its weights.
    if not (calls.sum(axis=1) == 0).any():
        output["micro_hit_ci95"] = np.quantile(
            whole[:, :, 1].sum(axis=1) / calls.sum(axis=1), [0.025, 0.975]
        ).tolist()
    return output


def main():
    cfg = load_config(ROOT / "configs/default.yaml")
    cells, week_chunks = {}, []
    for h in HORIZONS:
        raw = []
        for pair in PAIRS:
            path = ROOT / "reports/direction" / f"scored-{pair}-{h}.parquet"
            raw.append(checked_rows(path, h, cfg).assign(pair=pair, h=h))
        print(f"Checked {h} pre-lock source ({sum(len(f) for f in raw):,} origins).", flush=True)
        parts = [losses(test, p, prior) for _, test, p, prior in forecasts(pd.concat(raw))]
        observed = pd.concat(parts)
        for pair, frame in observed.groupby("pair"):
            cells[pair, h] = counts(frame)
        monday = observed.index.normalize() - pd.to_timedelta(observed.index.day_of_week, unit="D")
        observed["week"] = monday
        week_chunks.append(observed.groupby(["week", "pair", "h"])[COLS].sum())
        del raw, parts, observed

    weekly = pd.concat(week_chunks).sort_index()
    weeks = weekly.index.get_level_values(0).unique()
    # Build a UTC weekly grid, preserving outages as zero-count blocks.
    weeks = pd.date_range(weeks.min(), weeks.max(), freq="7D")
    pools = [weeks[weeks.year == y] for y in sorted(set(weeks.year))]
    ci = intervals(weekly, list(cells), pools)
    vals = list(cells.values())
    n = sum(v["calls"] for v in vals)
    rows = sum(v["rows"] for v in vals)
    hit = sum(v["hits"] for v in vals)
    active = [v["accuracy"] for v in vals if v["accuracy"] is not None]
    eligible = [
        v for v in vals if v["coverage"] >= COVERAGE and v["calls"] >= 200 and v["call_days"] >= 24
    ]
    macro_brier = float(np.mean([v["brier"] for v in vals]))
    prior_brier = float(np.mean([v["prior_brier"] for v in vals]))
    macro_log = float(np.mean([v["logloss"] for v in vals]))
    prior_log = float(np.mean([v["prior_logloss"] for v in vals]))
    gates = dict(
        all_cells_have_coverage=len(eligible) == len(HORIZONS) * len(PAIRS),
        all_cells_point_accuracy_ge_60=len(active) == len(vals) and min(active) >= CONFIDENCE,
        macro_ci_lower_ge_60=ci.get("macro_hit_ci95", [0.0])[0] >= CONFIDENCE,
        full_brier_and_logloss_beat_prior_and_coinflip=(
            macro_brier < min(prior_brier, 0.25) and macro_log < min(prior_log, np.log(2))
        ),
    )
    totals = dict(
        status="passes_development_screen" if all(gates.values()) else "fails_development_screen",
        rows=rows, calls=n, hits=hit, coverage=n / rows,
        micro_hit=hit / n if n else None,
        macro_hit_active_cells=float(np.mean(active)) if active else None,
        active_cells=len(active),
        macro_brier=macro_brier, prior_brier=prior_brier,
        macro_logloss=macro_log, prior_logloss=prior_log,
        prior_hits=sum(v["prior_hits"] for v in vals),
        raw_hits=sum(v["raw_hits"] for v in vals),
        gates={key: bool(value) for key, value in gates.items()},
        **ci,
    )
    print(json.dumps(
        dict(totals=totals, cells={" ".join(k): v for k, v in cells.items()}),
        indent=2, allow_nan=False,
    ))


if __name__ == "__main__":
    main()
