"""One frozen WinTrader 1h chart-indicator equation; historical research only.

Run from checkout: python -B scripts/jup_chart_blend.py
Screened Binance monthly ZIPs only; never uses locked, live or downloaded data.

Pre-score freeze: one logistic model, P(up)=sigmoid(b + sum(beta_i*x_i)),
L2 penalty 0.01 on the standardized weights, no penalty on the intercept.
Input x_i are the nine clipped point-in-time features in projection.features.
RSI and MACD are warmed continuously on past history; not a promise of bitwise
live parity. Use completed hourly candles with 60 closed one-minute inputs,
at least 722 contiguous hours through origin, and the exact next close. Fit
once on aligned 2024 BTC/SOL with equal asset weight and training-only
standardization. Test 2025 JUP, never used for fit, no date/threshold search.
Probabilistic target is up vs non-up; selected flats miss both directions.
The original archive does not prove data receipt at the exact bar close.

Fixed 60% and 70% confidence screens (both reported, neither chosen after
looking): >=5% eligible coverage, >=200 calls, >=12 active UTC weeks, and
>=10% of either side. Require selected hit-rate lower 95% paired week-bootstrap
bound >= the matching target, lower paired advantage >0 vs 2024 BTC/SOL
constant majority, reversal and transition-1 on the same calls, and lower
full-sample Brier vs constant and transition-1.

Result: 16,122 BTC/SOL fit rows, all 8,759 scheduled JUP test opportunities.
60% screen: 313 calls (3.573%), 172 correct (54.952%; week CI 49.19-60.75%),
vs 147 constant, 172 reversal and 174 transition-1 correct on the same rows;
3 flats and 191 days/53 weeks. 70% screen: zero calls; max confidence 65.46%.
Brier blend/prior/transition 0.2509533890 / 0.2503138301 / 0.2500799261.
Both fixed gates FAILED. Future-shock prefix check passed. This was already
examined development history; no JUP tuning, traded variants or live changes.
The script prints the reproducible raw-feature intercept and all nine weights.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("src").resolve()))
from wintrader import projection, pulse  # noqa: E402

PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
START = pd.Timestamp("2024-01-01", tz="UTC")
SPLIT = pd.Timestamp("2025-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
DATES = pd.date_range(START, pd.Timestamp("2025-12-01", tz="UTC"), freq="MS")
HOUR = pd.Timedelta(hours=1)
L2 = 0.01
FEATURES = (
    "rsi_osc", "macd_hist", "vwap_dev", "band_pos", "prior_range",
    "rel_vol", "last_move", "bar_close_loc", "fast_slow_vol",
)
SEED = 691


def read_month(pair, month):
    if pair not in PAIRS or month not in DATES:
        raise ValueError("Outside frozen archive allowlist")
    path = Path("data/minutes") / f"{pair}-1m-{month:%Y-%m}.zip"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or linked archive: {path}")
    data = pd.read_csv(path, header=None, usecols=[0, 2, 3, 4, 5])
    idx = pd.DatetimeIndex(pd.to_datetime(
        data.pop(0), unit="us" if month.year == 2025 else "ms", utc=True,
    ))
    end = month + pd.offsets.MonthBegin(1)
    if (
        idx.hasnans or not idx.is_monotonic_increasing or not idx.is_unique
        or idx.min() < month or idx.max() >= end or idx.max() >= STOP
        or not idx.floor("min").equals(idx)
    ):
        raise ValueError(f"Invalid timestamp bounds: {path}")
    data.columns = ["high", "low", "close", "volume"]
    values = data.to_numpy()
    if (
        not np.isfinite(values).all() or (data.low <= 0).any()
        or (data.close < data.low).any() or (data.close > data.high).any()
        or (data.volume < 0).any()
    ):
        raise ValueError(f"Invalid archived OHLCV: {path}")
    data.index = idx + pd.Timedelta(minutes=1)
    return data


def hourly(pair):
    dates = DATES[11:] if pair == "JUPUSDT" else DATES[:12]
    data = pd.concat([read_month(pair, m) for m in dates])
    limit = STOP if pair == "JUPUSDT" else SPLIT
    data = data[data.index < limit].asfreq("min")
    group = data.resample("h", label="right", closed="right")
    bars = group.agg(dict(high="max", low="min", close="last", volume="sum"))
    bars.loc[(group.close.count() != 60) | (bars.index >= limit)] = np.nan
    return bars


def grid(bars):
    x = pd.DataFrame(projection.features(bars), index=bars.index, columns=FEATURES)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid chart features")
    pulse_prob = pulse.estimate(bars.close)["p"]
    y = np.sign(bars.close.shift(-1) - bars.close)
    y_prev = np.sign(bars.close.diff())
    eligible = bars.close.rolling(722).count().eq(722) & y.notna()
    out = x.loc[eligible].assign(
        result=y[eligible], last=y_prev[eligible], pulse=pulse_prob.reindex(x.index[eligible]),
        target=x.index[eligible] + HOUR,
    )
    if out.pulse.isna().any():
        raise ValueError("Existing transition-1 did not cover an otherwise eligible row")
    return out


def verify_causality(bars):
    """No test-label-dependent masking: change future inputs and match prefix features."""
    at = 750
    early = bars.iloc[:at]
    prefix = projection.features(early)
    full = projection.features(bars.iloc[:at + 10])[:at]
    np.testing.assert_allclose(prefix, full, rtol=1e-13, atol=1e-13)
    altered = bars.iloc[:at + 10].copy()
    altered.iloc[at:] = altered.iloc[at:] * 1.25
    np.testing.assert_allclose(prefix, projection.features(altered)[:at], rtol=1e-13, atol=1e-13)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def fit(train):
    x = train[list(FEATURES)].to_numpy()
    y = (train.result.to_numpy() > 0).astype(float)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-12)
    d = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    beta = np.zeros(d.shape[1])
    reg = np.diag([0.0] + [L2] * (d.shape[1] - 1))
    for _ in range(40):
        p = sigmoid(d @ beta)
        w = p * (1 - p)
        h = d.T @ (d * w[:, None]) / len(y) + reg
        g = d.T @ (p - y) / len(y) + reg @ beta
        delta = np.linalg.solve(h, g)
        beta -= delta
        if np.max(np.abs(delta)) < 1e-10:
            break
    else:
        raise ValueError("Frozen optimizer did not converge")
    raw = beta[1:] / scale
    intercept = beta[0] - (mean * raw).sum()
    np.testing.assert_allclose(sigmoid(d @ beta), sigmoid(intercept + x @ raw), atol=1e-13)
    print(f"RAW clipped-feature equation: intercept {intercept:+.10f}")
    for name, weight in zip(FEATURES, raw, strict=True):
        print(f"  {name}: {weight:+.10f}")
    constant = (y.sum() + .5) / (len(y) + 1)
    return intercept, raw, constant


def week_ci(idx, numerators, support):
    columns = pd.DataFrame(numerators, index=idx)
    columns["support"] = support.astype(int)
    group = columns.resample("W-MON", closed="left", label="left").sum().to_numpy()
    rng = np.random.default_rng(SEED)
    picks = rng.integers(len(group), size=(10_000, len(group)))
    sums = group[picks].sum(axis=1)
    sums = sums[sums[:, -1] > 0]
    return np.quantile(sums[:, :-1] / sums[:, -1:], [.025, .975], axis=0)


def compare_selected(prob, rows, constant, cutoff, all_better):
    actual = rows.result.to_numpy()
    call = np.where(prob >= cutoff, 1, np.where(prob <= 1 - cutoff, -1, 0))
    used = call != 0
    n = int(used.sum())
    coverage = n / len(rows)
    total_sched = int((STOP - SPLIT) / HOUR) - 1
    print(f"Cutoff {cutoff:.2f}: {n}/{len(rows)} eligible ({coverage:.3%}); "
          f"{n}/{total_sched} scheduled ({n / total_sched:.3%})")
    if not n:
        print("  no selected hit rate; gate NOT MET")
        return
    clock = rows.index[used]
    weeks = len((clock.normalize() - pd.to_timedelta(clock.dayofweek, unit="d")).unique())
    days = len(clock.normalize().unique())
    prior = 1 if constant > .5 else -1
    reversal = np.where(rows["last"].to_numpy() == 0, prior, -rows["last"].to_numpy())
    prior_side = np.full(len(rows), prior)
    pulse_side = np.where(rows.pulse.to_numpy() > .5, 1, -1)
    hit = used & (actual == call)
    match = [used & (actual == x) for x in (prior_side, reversal, pulse_side)]
    deltas = [hit.astype(int) - x.astype(int) for x in match]
    ci = week_ci(rows.index, dict(zip(
        ("hit", "prior", "reversal", "transition"),
        [hit.astype(int), *deltas], strict=True,
    )), used)
    up = (call[used] > 0).mean()
    print(f"  hit {hit.sum()}/{n} ({hit.sum()/n:.3%}); same rows prior/reversal/transition "
          f"{[int(x.sum()) for x in match]}; flat {sum(actual[used] == 0)}; up {up:.3%}; "
          f"{days} days/{weeks} UTC weeks")
    print(f"  paired 95% week CI in [hit, gain-prior, gain-reversal, gain-transition]: {ci}")
    gate = (
        coverage >= .05 and n >= 200 and weeks >= 12 and .1 <= up <= .9 and all_better
        and ci[0, 0] >= cutoff and (ci[0, 1:] > 0).all()
    )
    print("  frozen direction gate:", "MET (development only)" if gate else "NOT MET")


def score(rows, intercept, beta, prior):
    x = rows[list(FEATURES)].to_numpy()
    p = sigmoid(intercept + x @ beta)
    y = (rows.result.to_numpy() > 0).astype(int)
    probs = {"blend": p, "prior": np.full(len(rows), prior), "transition": rows.pulse.to_numpy()}
    losses = {}
    for k, q in probs.items():
        losses[k] = (q - y) ** 2
        logs = -np.log(np.where(y, q, 1 - q)).mean()
        print(f"{k}: Brier {losses[k].mean():.10f}, log loss {logs:.10f}")
    print("Paired 95% week CI Brier differences vs prior and transition:",
          week_ci(rows.index, {k: losses["blend"] - losses[k] for k in ("prior", "transition")},
                  np.ones(len(rows), dtype=bool)))
    print(f"Median/90th/99th/max reported confidence: "
          f"{np.quantile(np.maximum(p, 1-p), [.5,.9,.99,1.0])}")
    better = all(losses["blend"].mean() < losses[k].mean() for k in ("prior", "transition"))
    for cutoff in (.60, .70):
        compare_selected(p, rows, prior, cutoff, better)


def main():
    btc, sol = [grid(hourly(x)) for x in PAIRS[:2]]
    shared = btc.index.intersection(sol.index)
    if len(shared) < 7500:
        raise ValueError("Too little continuous pooled training history")
    train = pd.concat([btc.loc[shared], sol.loc[shared]])
    if not (train.target < SPLIT).all():
        raise ValueError("Training crosses JUP test date")
    print(f"BTC/SOL fit rows {len(train)} over {len(shared)} aligned origins", flush=True)
    intercept, raw, constant = fit(train)
    hj = hourly("JUPUSDT")
    verify_causality(hj)
    rows = grid(hj)
    test = rows.loc[(rows.index >= SPLIT) & (rows.target < STOP)]
    if test.empty:
        raise ValueError("No matched JUP test rows")
    print(f"JUP test {len(test)} (no JUP fit); future-shock causality test passed", flush=True)
    score(test, intercept, raw, constant)
    print("Development archives only. Zero traded trials; no live integration.")


if __name__ == "__main__":
    main()
