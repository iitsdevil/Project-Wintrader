"""Frozen offline Jupiter multi-timeframe momentum/shift equation; no trades.

Run from checkout: python -B scripts/jup_multiframe_momentum.py
One shared pooled BTC/SOL logistic slope vector with two horizon intercepts.

Frozen design: 2021-24 pooled BTC/SOL only, with aligned history and equal
asset/horizon weights. Score native 15m / 1h JUP bars from Jan 2025 through
Feb 13 2026. All targets strictly before the locked cutoff. Use Dec 2024
for JUP warm-up, not fitting. A modeled one-minute receipt lag makes each
native feature use its last scheduled completed parent (missing -> abstain),
not the just-closing bar. Archives do not prove actual receipt/latency.

Nested control: own normalized closed 5m, 15m and 1h momentum. Candidate adds
fixed all-three sign agreement, short-vs-long momentum times fast/slow
realized-volatility shift, and matched 15m/1h market direction. Market context
is the other BTC/SOL asset during fit, and the mean of both for JUP. Same-row
controls also include fit-only horizon prior and lagged reversal. Positive
outcome versus non-up is the Brier target; flats miss either direction call.

Gate frozen at p>=.60 / p<=.40 and separately p>=.70 / p<=.30: >=95% usable
data, >=5% eligible and scheduled coverage, >=200 calls across >=12 UTC weeks,
>=10% each sign, 98.75% paired week bounds lower accuracy >= corresponding
target and lower improvement >0 vs all controls, better Brier than nested and
prior. Shared 10k UTC-week bootstrap, seed 639, four prespecified screens and
cross-horizon claims require both horizons pass.

Result (development history, not independent final or live validation):
Four synthetic clock/gap/boundary tests passed. Paired test 39,263 15m and
9,815 1h, both full scheduled support. 60% confidence: 80/155 (51.61%;
0.395% coverage) and 12/23 (52.17%; 0.234%), each tied matched nested.
98.75% accuracy intervals 40.91-62.84% and 26.67-77.78%. No 70% calls.
Brier candidate vs nested: 0.249494957 vs 0.249477202 (15m);
0.249546035 vs 0.249655391 (1h), with week interval spanning zero in both.
Both gates FAILED. No threshold changes, trades, or live integration.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
TRAIN = pd.Timestamp("2021-01-01", tz="UTC")
TEST = pd.Timestamp("2025-01-01", tz="UTC")
STOP = pd.Timestamp("2026-02-14", tz="UTC")
H = ("15min", "1h")
S = ("5min", *H)
M = pd.Timedelta(minutes=1)
L2 = 0.01
BASE = ("m5", "m15", "m60")
FULL = (*BASE, "agreement", "shift", "market15", "market60")
WEEKS = pd.date_range("2024-12-30", "2026-02-09", freq="W-MON", tz="UTC")
DRAWS = np.random.default_rng(639).integers(len(WEEKS), size=(10000, len(WEEKS)))


def archive_dates(pair):
    if pair not in PAIRS:
        raise ValueError("Unregistered pair")
    start = pd.Timestamp("2024-12-01", tz="UTC") if pair == "JUPUSDT" else TRAIN
    months = [s.strftime("%Y-%m") for s in pd.date_range(
        start, pd.Timestamp("2026-01-01", tz="UTC"), freq="MS",
    )]
    return months + [f"2026-02-{i:02d}" for i in range(1, 14)]


def five_minute(minute):
    groups = minute.resample("5min", closed="right", label="right")
    return groups.last().where(groups.count().eq(5))


def read_5m(pair):
    pieces = []
    for name in archive_dates(pair):
        d = pd.Timestamp(name if len(name) == 10 else name + "-01", tz="UTC")
        end = d + (pd.offsets.Day(1) if len(name) == 10 else pd.offsets.MonthBegin(1))
        path = Path("data/minutes") / f"{pair}-1m-{name}.zip"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or linked archive: {path}")
        raw = pd.read_csv(path, header=None, usecols=[0, 4])
        idx = pd.DatetimeIndex(pd.to_datetime(raw[0], unit="us" if d.year >= 2025 else "ms",
                                               utc=True))
        last = raw[4].to_numpy(dtype=float)
        if (
            idx.hasnans or not idx.is_monotonic_increasing or not idx.is_unique
            or idx.min() < d or idx.max() >= end or end > STOP
            or not idx.floor("min").equals(idx) or not np.isfinite(last).all() or (last <= 0).any()
        ):
            raise ValueError(f"Invalid archive timestamps or price: {path}")
        close = pd.Series(last, index=idx + M)
        pieces.append(five_minute(close.loc[close.index < STOP]))
    raw = pd.concat(pieces)
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("Invalid closed five-minute timeline")
    return raw.asfreq("5min").loc[lambda x: x.index < STOP]


def calc(five):
    prices = {"5min": five}
    for freq in H:
        g = five.resample(freq, closed="right", label="right")
        prices[freq] = g.last().where(g.count().eq(int(pd.Timedelta(freq) / pd.Timedelta("5min"))))
    r = {key: np.log(px).diff() for key, px in prices.items()}
    mom = {
        key: (r[key] / r[key].shift().rolling(n).std().replace(0, np.nan)).clip(-5, 5)
        for key, n in zip(S, (72, 24, 24), strict=True)
    }
    s2 = r["5min"] ** 2
    ratio = s2.rolling(12).mean() / s2.shift(12).rolling(72).mean().replace(0, np.nan)
    regime = (0.5 * np.log(ratio.where(ratio > 0))).clip(-2, 2)
    return prices, r, mom, regime


def available(series, issue, freq):
    closes = (issue - M).floor(freq)
    age = issue - closes
    if not ((age >= M) & (age < pd.Timedelta(freq) + M)).all():
        raise ValueError("Stale or unavailable parent")
    return series.reindex(closes).to_numpy()


def grid(own, peer, h):
    prices, ret, mom, v = own
    px = prices[h]
    t = px.index[px.index + pd.Timedelta(h) < STOP]
    out = pd.DataFrame(
        {k: available(mom[f], t, f) for k, f in zip(BASE, S, strict=True)}, index=t,
    )
    m5, m15, m60 = (out[k] for k in BASE)
    out["agreement"] = np.where((m5 > 0) & (m15 > 0) & (m60 > 0), 1,
                                np.where((m5 < 0) & (m15 < 0) & (m60 < 0), -1, 0))
    out["shift"] = (m5 - m60) * available(v, t, "5min")
    for k, f in (("market15", "15min"), ("market60", "1h")):
        out[k] = np.mean([available(q[2][f], t, f) for q in peer], axis=0)
    out["rev_return"] = available(ret[h], t, h)
    out["actual"] = np.sign(px.shift(-1) - px).reindex(t)
    out["target"] = t + pd.Timedelta(h)
    out["hourly"] = int(h == "1h")
    out["h"] = h
    return out.dropna()


def synthetic():
    t = pd.date_range("2024-12-27", periods=6*1440, freq="min", tz="UTC")
    j = np.arange(len(t))
    close = pd.Series(100 * np.exp(j/50000 + .01*np.sin(j/99) + .008*np.cos(j/780)), index=t)
    origin = pd.Timestamp("2024-12-31 13:00", tz="UTC")
    other = calc(five_minute(close))
    before = grid(other, [other], "1h")
    at_origin = close.copy()
    at_origin.loc[origin] *= 1.7
    after = grid(calc(five_minute(at_origin)), [other], "1h")
    np.testing.assert_allclose(before.loc[origin, list(FULL)].to_numpy(dtype=float),
                               after.loc[origin, list(FULL)].to_numpy(dtype=float))
    prev = close.copy()
    prev.loc[origin - pd.Timedelta("1h")] *= 1.01
    causal = grid(calc(five_minute(prev)), [other], "1h")
    if before.loc[origin, "m60"] == causal.loc[origin, "m60"]:
        raise AssertionError("Latest eligible fully closed hour had no effect")
    gap = close.drop(origin - pd.Timedelta("1h") - M)
    missing = grid(calc(five_minute(gap)), [other], "1h")
    if origin in missing.index:
        raise AssertionError("Missing constituent minute passed")
    cross = pd.Timestamp("2024-12-31 23:00", tz="UTC")
    if not (cross in before.index and cross not in before[before.target < TEST].index):
        raise AssertionError("Training label crossing boundary was not rejected")
    print("Four synthetic checks passed: close lag, eligible response, parent gap, target cutoff.",
          flush=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def weights_and_groups(data):
    count = data.groupby(["pair", "h"]).actual.transform("size").to_numpy()
    w = 1 / count
    return w / w.sum()


def design_intercepts(frame):
    k = frame.hourly.to_numpy()
    return np.column_stack((1-k, k))


def fit_predict(data, test, features):
    w = weights_and_groups(data)
    y = (data.actual.to_numpy() > 0).astype(int)
    x = data[list(features)].to_numpy()
    center = w @ x
    std = np.maximum(np.sqrt(w @ (x - center)**2), 1e-12)
    a = np.column_stack((design_intercepts(data), (x - center) / std))
    reg = np.diag([0, 0, *([L2] * len(features))])
    b = np.zeros(a.shape[1])
    for _ in range(40):
        p = sigmoid(a @ b)
        h = a.T @ (a * (w*p*(1-p))[:, None]) + reg
        g = a.T @ (w*(p-y)) + reg @ b
        diff = np.linalg.solve(h, g)
        b -= diff
        if np.max(np.abs(diff)) < 1e-10:
            break
    else:
        raise ValueError("Fixed optimizer did not converge")
    raw = b[2:] / std
    intercepts = b[:2] - center @ raw
    print(f"{features}: raw intercepts={intercepts}; raw weights={raw}", flush=True)
    np.testing.assert_allclose(sigmoid(a @ b), sigmoid(design_intercepts(data) @ intercepts
                                                     + x @ raw), atol=1e-13)
    return sigmoid(design_intercepts(test) @ intercepts + test[list(features)].to_numpy() @ raw)


def prior_rate(train):
    priors = {}
    for h in H:
        p = train[train.h == h].actual
        priors[h] = ((p > 0).sum() + .5) / (len(p) + 1)
    return priors


def interval(rows, values, support):
    o = pd.DataFrame(values, index=rows.index)
    o["n"] = support.astype(int)
    values_by_week = o.resample("W-MON", label="left", closed="left").sum().reindex(
        WEEKS, fill_value=0,
    ).to_numpy()
    s = values_by_week[DRAWS].sum(axis=1)
    s = s[s[:, -1] > 0]
    return np.quantile(s[:, :-1] / s[:, -1:], [.00625, .99375], axis=0)


def tier(rows, cutoff, pri, better):
    h = rows.h.iloc[0]
    expected = int((STOP - TEST)/pd.Timedelta(h)) - 1
    actual = rows.actual.to_numpy()
    model = rows.new.to_numpy()
    pick = np.where(model >= cutoff, 1, np.where(model <= 1-cutoff, -1, 0))
    use = pick != 0
    n = int(use.sum())
    print(f"{h} cutoff {cutoff:.2f}: {n}/{len(rows)} eligible ({n/len(rows):.3%}), "
          f"{n}/{expected} scheduled ({n/expected:.3%})", flush=True)
    if n == 0:
        print("  Zero calls; no selected hit rate; gate NOT MET.", flush=True)
        return False
    prior_side = 1 if pri > .5 else -1
    base = np.where(rows.base.to_numpy() > .5, 1, -1)
    reversals = -np.sign(rows.rev_return.to_numpy())
    reversals = np.where(reversals != 0, reversals, prior_side)
    tests = [base, np.full(len(rows), prior_side), reversals]
    hits = use & (pick == actual)
    comps = [use & (side == actual) for side in tests]
    days = rows.index[use].normalize()
    weeks = len((days - pd.to_timedelta(days.dayofweek, unit="D")).unique())
    mix = (pick[use] > 0).mean()
    ci = interval(
        rows, dict(zip(("hit", "gain_base", "gain_prior", "gain_reversal"),
                       [hits.astype(int), *[hits.astype(int)-x.astype(int) for x in comps]],
                       strict=True)), use,
    )
    print(f"  {hits.sum()}/{n} correct ({hits.sum()/n:.3%}), nested/prior/reversal "
          f"{[int(x.sum()) for x in comps]} correct; {weeks} weeks/{days.nunique()} days; "
          f"{mix:.3%} up, {int((actual[use] == 0).sum())} flats. 98.75% paired bounds {ci}",
          flush=True)
    gate = (len(rows)/expected >= .95 and n/expected >= .05 and n/len(rows) >= .05
            and n >= 200 and weeks >= 12 and .1 <= mix <= .9 and better
            and ci[0,0] >= cutoff and (ci[0,1:] > 0).all())
    print("  Fixed gate", "MET (development only)." if gate else "NOT MET.", flush=True)
    return bool(gate)


def summarize(test, priors):
    gates = {}
    for h in H:
        rows = test[test.h == h]
        y = (rows.actual > 0).to_numpy()
        p = priors[h]
        briers = {}
        for k, q in {"nested": rows.base, "candidate": rows.new, "prior": np.full(len(rows), p)}.items():
            briers[k] = (q-y)**2
            logs = -np.log(np.where(y, q, 1-q))
            print(f"{h} {k}: Brier {briers[k].mean():.9f}, log loss {np.mean(logs):.9f}")
        print("  paired UTC-week Brier differences vs nested and prior:",
              interval(rows, {k:briers["candidate"]-briers[k] for k in ("nested","prior")},
                       np.ones(len(rows), dtype=bool)))
        print(f"  max candidate confidence {np.maximum(rows.new, 1-rows.new).max():.4%}")
        better = briers["candidate"].mean() < min(briers[k].mean() for k in ("nested","prior"))
        for cutoff in (.60, .70):
            gates[h, cutoff] = tier(rows, cutoff, p, better)
    print("Cross-horizon conjunctive screens:",
          {x: all(gates[h,x] for h in H) for x in (.60, .70)}, flush=True)


def main():
    synthetic()
    if sys.argv[1:] == ["--self-test"]:
        return
    if sys.argv[1:]:
        raise ValueError("Only --self-test is supported")
    caches = {}
    for pair in PAIRS:
        caches[pair] = calc(read_5m(pair))
        print(f"Read explicitly allowlisted historical archives for {pair}.", flush=True)
    btc, sol, jup = (caches[pair] for pair in PAIRS)
    train = []
    test = []
    for h in H:
        a, b = grid(btc, [sol], h), grid(sol, [btc], h)
        ix = a.index.intersection(b.index)
        ix = ix[(ix >= TRAIN) & (ix + pd.Timedelta(h) < TEST)]
        if len(ix) < .92 * (TEST - TRAIN) / pd.Timedelta(h):
            raise ValueError(f"Too few common past training rows for {h}")
        train.extend([a.loc[ix].assign(pair=PAIRS[0]), b.loc[ix].assign(pair=PAIRS[1])])
        held = grid(jup, [btc, sol], h)
        held = held[(held.index >= TEST) & (held.target < STOP)]
        if held.empty:
            raise ValueError("Empty JUP test")
        test.append(held)
        print(f"{h} train BTC and SOL {len(ix)} each; matched JUP {len(held)}.", flush=True)
    train, test = pd.concat(train), pd.concat(test)
    if "JUPUSDT" in train.pair.unique() or (train.target >= TEST).any():
        raise ValueError("Fit provenance breached")
    test["base"] = fit_predict(train, test, BASE)
    test["new"] = fit_predict(train, test, FULL)
    summarize(test, prior_rate(train))
    print("Previously examined development history; no direction promotion, trading or holdout use.")


if __name__ == "__main__":
    main()
