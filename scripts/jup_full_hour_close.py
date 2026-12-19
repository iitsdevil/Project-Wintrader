"""Frozen full-coverage offline Jupiter next-hour point and direction test.

Run from checkout with `python -B scripts/jup_full_hour_close.py`.
Use existing allowlisted Binance spot archives only. No downloads or trading.

Designed before scoring: issue at native hour T plus modeled 60s receipt lag,
feature inputs end at T, and predict C(T+1h) using known anchor C(T) (~59 min
forecast lead). Report strict direction implied by the displayed point;
actual flat or unchanged predicted point gets no direction credit. One
predicted price for every complete eligible hour, not a confidence filter.
No receipt history, order execution, users' funds, or live validation implied.

One shared robust regression with fit-only X standardization and equal weights
on aligned BTC and SOL training origins 2021-24 (no JUP fit). Features: fixed
native standardized 5m/15m/1h recent returns, short/long return crossed with
the fixed fast/slow volatility shift, and existing transition-1 P(up)-0.5.
Huber delta 1, L2 0.01, unpenalized intercept. The target is next native
hourly log return divided by trailing 48-hour mean absolute completed hourly
log return (floor 1e-8). Exact point C(T)*exp(scale*(intercept+weight dot X)).
Sample masks and no confidence cutoff applied equally to candidate/controls.
Train targets end before Jan 1 2025; JUP test Jan 1 2025 through Feb 13 2026,
with every target strictly before the lock. Necessary warm-up starts Dec 2024.

Frozen test gate: >=95% scheduled coverage, >=1% lower MAE vs unchanged with
upper paired 95% UTC-week difference <0, lower direction accuracy bound >=60%
and lower advantage bounds >0 vs exact transition-1, reversal, and BTC/SOL
fit-only majority. 65% lower-bound ambition reported too. Bootstrap 10,000
shared whole-UTC-week resamples, seed 612. Median error and within 50bp of
actual (relative to anchor) are descriptive, not alternate gates.

Before JUP or coefficient fit, an extra initial 33,000 aligned training
hour guard stopped because archival gaps reset the 722-bar window. The
guard alone was revised to require two full-year equivalents (17,520):
the same source windows, contiguous/matched masks, features, loss, and all
test quality gates remained fixed. Final fit had 29,319 aligned origins
(58,638 rows) before opening JUP.

Results: 9,815/9,815 (100%) JUP coverage; 126 outcome flats; no estimated
price ties. Candidate direction 4,979/9,815 (50.728%; week 95% CI
49.705-51.723%), vs reversal 4,998 (50.922%), transition-1 4,865
(49.567%), and prior 4,902 (49.944%). Point vs unchanged: MAE
82.770299 vs 82.895178 bp, delta 95% CI [-0.2942655,+0.0368773] bp;
median absolute error 58.934319 vs 59.158633 bp; within 50bp 43.444%
vs 43.138%. First available example printed: known 0.81690000 USDT,
forecast 0.81758203 UP for Jan 1 2025 01:00 UTC, actual 0.83950000 USDT.
Both quality gates FAILED; no changed thresholds, trades, or live integration.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("scripts").resolve()))
from jup_multiframe_momentum import (  # noqa: E402
    PAIRS, TEST, STOP, TRAIN, WEEKS, calc, five_minute, read_5m,
)

sys.path.insert(0, str(Path("src").resolve()))
from wintrader import pulse  # noqa: E402

H = pd.Timedelta(hours=1)
DELAY = pd.Timedelta(minutes=1)
FEATURES = ("m5", "m15", "m60", "shift", "transition_centered")
L2 = 0.01
DELTA = 1.0
FLOOR = 1e-8
N = int((STOP - TEST) / H) - 1
DRAWS = np.random.default_rng(612).integers(len(WEEKS), size=(10_000, len(WEEKS)))


def candles(five):
    prices, past, momentum, regime = calc(five)
    price = prices["1h"]
    x = pd.DataFrame({
        "m5": momentum["5min"].reindex(price.index),
        "m15": momentum["15min"].reindex(price.index),
        "m60": momentum["1h"],
    }, index=price.index)
    x["shift"] = (x.m5 - x.m60) * regime.reindex(price.index)
    x["anchor"] = price
    x["scale"] = past["1h"].abs().rolling(48).mean().clip(lower=FLOOR)
    x["last_return"] = past["1h"]
    p = pulse.estimate(price).p
    x["transition_centered"] = p.reindex(price.index) - .5
    x["issued"] = price.index + DELAY
    x["target"] = price.index + H
    x["actual"] = price.shift(-1)
    x["result"] = np.sign(x.actual - x.anchor)
    x["hour_support"] = price.rolling(722).count().eq(722)
    return x


def qualified(grid, start, stop):
    # Test features stop at the anchor; target price is only consumed to score or fit.
    chosen = grid.loc[(grid.index >= start) & (grid.target < stop) & grid.hour_support]
    cols = [*FEATURES, "anchor", "scale", "last_return", "actual", "result"]
    chosen = chosen.dropna(subset=cols)
    if (chosen.issued >= chosen.target).any() or not np.isfinite(chosen[cols]).all().all():
        raise ValueError("Invalid timing or price")
    return chosen


def synthetic():
    timestamps = pd.date_range("2024-11-25", periods=40*1440, freq="min", tz="UTC")
    x = np.arange(len(timestamps))
    p = pd.Series(100*np.exp(x/250000 + .01*np.sin(x/97) + .01*np.cos(x/383)), index=timestamps)
    t = pd.Timestamp("2024-12-31 12:00", tz="UTC")
    before = candles(five_minute(p))
    cols = [*FEATURES, "anchor", "last_return", "scale"]
    later = p.copy()
    later.loc[t + DELAY] *= 1.16
    later.loc[t + pd.Timedelta(minutes=5)] *= 1.03
    later.loc[t + H] *= 1.10
    after = candles(five_minute(later))
    want = before.loc[t, cols].to_numpy(dtype=float)
    got = after.loc[t, cols].to_numpy(dtype=float)
    if not np.isfinite(want).all() or after.loc[t,"actual"] == before.loc[t,"actual"]:
        raise AssertionError("Future shock guard was vacuous")
    np.testing.assert_allclose(want, got)
    altered = p.copy()
    altered.loc[t] *= 1.05
    seen = candles(five_minute(altered))
    if seen.loc[t,"anchor"] == before.loc[t,"anchor"] or seen.loc[t,"m60"] == before.loc[t,"m60"]:
        raise AssertionError("Known anchor/feature should respond to its own last close")
    gap = p.drop(t - pd.Timedelta(minutes=2))
    missing = candles(five_minute(gap))
    if t in qualified(missing, TRAIN, STOP).index:
        raise AssertionError("Partial 1h candle was internally fabricated")
    cut = pd.Timestamp("2024-12-31 23:00", tz="UTC")
    if cut not in qualified(before, TRAIN, STOP).index or cut in qualified(before, TRAIN, TEST).index:
        raise AssertionError("Target equal to fit cutoff was incorrectly accepted")
    if before.loc[t,"issued"] != t+DELAY or before.loc[t,"target"] != t+H:
        raise AssertionError("Modeled issue clock wrong")
    print("Five synthetic tests passed: future influence, anchor, gap, boundary, receipt.", flush=True)


def huber(fit):
    x = fit[list(FEATURES)].to_numpy()
    y = np.log(fit.actual.to_numpy()/fit.anchor.to_numpy()) / fit.scale.to_numpy()
    weights = 1 / fit.groupby("pair").anchor.transform("size").to_numpy()
    weights /= weights.sum()
    center = weights @ x
    std = np.maximum(np.sqrt(weights @ (x-center)**2), 1e-12)
    d = np.column_stack((np.ones(len(x)), (x-center)/std))
    penalty = np.diag([0., *([L2]*len(FEATURES))])
    b = np.zeros(d.shape[1])
    for _ in range(120):
        resid = np.abs(y - d @ b)
        w = weights * np.minimum(1, DELTA/np.maximum(resid, 1e-12))
        nxt = np.linalg.solve(d.T @ (d*w[:,None]) + penalty, d.T @ (w*y))
        if np.max(np.abs(nxt-b)) < 1e-10:
            b = nxt
            break
        b = nxt
    else:
        raise ValueError("Fixed Huber fit did not converge")
    raw = b[1:] / std
    intercept = float(b[0]-center @ raw)
    np.testing.assert_allclose(d @ b, intercept+x @ raw, rtol=5e-12, atol=1e-12)
    prior = ((fit.result > 0).sum()+.5)/(len(fit)+1)
    print(f"Price normalized-return intercept {intercept:+.10f} ; fit prior={prior:.10f}")
    for name, val in zip(FEATURES, raw, strict=True):
        print(f"  {name}: {val:+.10f}")
    return intercept, raw, prior


def block_ci(index, terms):
    s = pd.DataFrame(terms, index=index)
    s["n"] = 1
    weekly = s.resample("W-MON", label="left", closed="left").sum().reindex(
        WEEKS, fill_value=0,
    ).to_numpy()
    draws = weekly[DRAWS].sum(axis=1)
    draws = draws[draws[:, -1] > 0]
    return np.quantile(draws[:, :-1]/draws[:, -1:], [.025,.975], axis=0)


def score(test, intercept, raw, prior):
    x = test[list(FEATURES)].to_numpy()
    p, a = test.anchor.to_numpy(), test.actual.to_numpy()
    adjusted = test.scale.to_numpy() * (intercept + x @ raw)
    estimate = p*np.exp(adjusted)
    if not np.isfinite(estimate).all() or (estimate <= 0).any():
        raise ValueError("Invalid point estimate")
    base_error = (np.abs(p-a)/p)*10000
    error = (np.abs(estimate-a)/p)*10000
    actual = test.result.to_numpy()
    predicted = np.sign(estimate - p)
    const_side = 1 if prior > .5 else -1
    reversal = -np.sign(test.last_return.to_numpy())
    reversal = np.where(reversal != 0, reversal, const_side)
    refs = {
        "transition-1": np.where(test.transition_centered.to_numpy() > 0, 1, -1),
        "reversal": reversal,
        "fit-prior": np.full(len(test), const_side),
    }
    hit = ((actual == predicted) & (predicted != 0)).astype(int)
    comp = {key: (actual == side).astype(int) for key, side in refs.items()}
    terms = {"mae_delta_bps": error-base_error, "hit":hit, **{k:hit-v for k,v in comp.items()}}
    ci = dict(zip(terms, block_ci(test.index, terms).T, strict=True))
    print(f"Forecast all {len(test)}/{N} scheduled eligible ({len(test)/N:.3%}); "
          f"missing {N-len(test)}; actual flats {sum(actual==0)}; "
          f"predicted ties {sum(estimate==p)}; UP {sum(predicted==1)} / DOWN {sum(predicted==-1)}.")
    print(f"Point vs unchanged: MAE {error.mean():.6f}/{base_error.mean():.6f} bp; median "
          f"absolute {np.median(error):.6f}/{np.median(base_error):.6f} bp; within 50bp "
          f"{int((error<=50).sum())}/{int((base_error<=50).sum())} of {len(test)} "
          f"({(error<=50).mean():.3%}/{(base_error<=50).mean():.3%}).")
    print(f"Direction {hit.sum()}/{len(hit)} ({hit.mean():.3%}); " + ", ".join(
        f"{k} {v.sum()}/{len(v)} ({v.mean():.3%})" for k,v in comp.items()
    ))
    print("Paired 95% UTC-week bounds:", {k: [float(z) for z in v] for k,v in ci.items()})
    print(f"First eligible archived example: issue {test.issued.iloc[0]}, target "
          f"{test.target.iloc[0]}, known {p[0]:.8f} USDT, predicted {estimate[0]:.8f} "
          f"USDT, actual {a[0]:.8f} USDT; {'UP' if predicted[0]>0 else 'DOWN' if predicted[0]<0 else 'FLAT'}.")
    price_pass = error.mean() <= .99*base_error.mean() and ci["mae_delta_bps"][1]<0
    direction_pass = ci["hit"][0]>=.60 and all(ci[k][0]>0 for k in refs)
    gate = len(test)/N>=.95 and price_pass and direction_pass
    print(f"Prespecified gate {'MET (development only)' if gate else 'NOT MET'}; "
          f"price={price_pass}, 60% direction={direction_pass}, "
          f"65% lower bound={ci['hit'][0]>=.65}.")
    print("Previously examined historical archives, not live evidence or a trading claim.")


def main():
    synthetic()
    if sys.argv[1:] == ["--self-test"]:
        return
    if sys.argv[1:]:
        raise ValueError("Only --self-test is supported")
    x, y = [qualified(candles(read_5m(p)), TRAIN, TEST) for p in PAIRS[:2]]
    aligned = x.index.intersection(y.index)
    if len(aligned) < 2 * 365 * 24:
        raise ValueError(f"Insufficient matched BTC/SOL origins: {len(aligned)}")
    fit = pd.concat([x.loc[aligned].assign(pair=PAIRS[0]), y.loc[aligned].assign(pair=PAIRS[1])])
    if (fit.target >= TEST).any():
        raise ValueError("Fitting provenance breached")
    print(f"Fit only {len(aligned)} aligned BTC/SOL origins ({len(fit)} rows).", flush=True)
    offset, coef, prior = huber(fit)
    jup = qualified(candles(read_5m(PAIRS[2])), TEST, STOP)
    if jup.empty:
        raise ValueError("No matched JUP test")
    score(jup, offset, coef, prior)


if __name__ == "__main__":
    main()
