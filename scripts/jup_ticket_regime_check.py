"""Fixed development-only pooled 15m quote-value-per-print interaction check.

Reproduce with `python -B scripts/jup_ticket_regime_check.py` from the checkout.
Uses only existing 2024-2025 spot minute ZIPs; no network, no newer dates or
locked holdout, no orders or market simulation, no production or ledger writes.
Binance archive schema: https://github.com/binance/binance-public-data#klines

Prior art in this checkout: architecture order-flow section, orderflow.py, and
results/orderflow.csv already studied trade-size/count z-scores in the group
ablation (3/9 Brier improvements; group remains disabled). This test adds only
one fixed three-way interaction, not the raw terms as new inputs. Local
quote value per print is total quote turnover divided by count, not individual
trader identity, order size, directional order flow, nor exchange depth.

Before scoring: one shared BTC/SOL/JUP logistic model; pooled train gives each
asset equal total weight, with a fixed L2 0.005 in standardized space. Collapse
complete 15m bars, predict the next 15m close. Include last and four-bar return,
fast/slow absolute-return volatility, mean quote value per print relative to
the previous 96 complete bars, and all three lower-order pairwise interactions
in BOTH fits. The candidate adds the triple interaction only. Start with 2024
training; expanding monthly 2025 test blocks exclude labels touching the next
block. Standardization is fit on past data, and features use only closed bars.
Train Brier target is strictly up vs non-up; flat outcomes are scored as
misses for either side in selected accuracy.

Frozen gate for JUP: say up at p>=.60, down at p<=.40; require >=5% of eligible
rows called, >=200 calls spanning >=12 UTC weeks, >=10% of each side, lower
95% selected-accuracy bound >=60%, lower paired gain bound >0 vs both ablation
and reversal (5,000 fixed-seed whole-week bootstrap samples), and lower Brier.
Same-call always-up/down included descriptively. No changed cutoffs after run.

Result: one test on 105,084 paired 2025 origins across the three coins.
JUP 35,028 eligible, 29 calls (0.083%), 11/29 correct (37.93%): exactly the
paired ablation count, worse than reversal (14/29), despite Brier improving
0.24952837 to 0.24950032. BTC 59 calls at 55.93%; SOL 42 at 50%. JUP gate
FAILED. This is repeatedly used development history, not confirmatory live
evidence. Do not advance or tune this exact feature. Zero traded trials.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
MONTHS = pd.date_range("2024-01-01", "2025-12-01", freq="MS", tz="UTC")
STEP = pd.Timedelta(minutes=15)
CUTOFF = pd.Timestamp("2026-01-01", tz="UTC")
BASE = ["r1", "r4", "ticket", "vol", "rt", "rv", "tv"]
ALT = [*BASE, "rtv"]
# Fixed L2 in standardized space; no per-coin parameter or threshold.
L2 = 0.005
DATA = Path("data/minutes")


def read_minutes(pair):
    if pair not in PAIRS:
        raise ValueError("Unregistered pair")
    files = []
    for start in MONTHS:
        month = start.strftime("%Y-%m")
        src = DATA / f"{pair}-1m-{month}.zip"
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Missing or linked archive: {src}")
        a = pd.read_csv(src, usecols=[0, 4, 7, 8], header=None)
        t = pd.DatetimeIndex(pd.to_datetime(a.pop(0), unit="us" if start.year == 2025 else "ms",
                                            utc=True))
        end = start + pd.offsets.MonthBegin(1)
        if (t.hasnans or not t.is_monotonic_increasing or not t.is_unique or t.min() < start
                or t.max() >= end or t.max() >= CUTOFF or not t.floor("min").equals(t)):
            raise ValueError(f"Invalid/unregistered time range: {src}")
        a.index = t
        a.columns = ["price", "quote", "prints"]
        if (not np.isfinite(a.to_numpy()).all() or (a.price <= 0).any() or
                (a[["quote", "prints"]] < 0).any().any() or
                ((a.prints == 0) != (a.quote == 0)).any()):
            raise ValueError(f"Invalid archive values: {src}")
        files.append(a)
    return pd.concat(files).asfreq("min")


def features(minute):
    g = minute.resample(STEP, label="right")
    b = g.agg({"price":"last","quote":"sum","prints":"sum"})
    b.loc[g.price.count() != 15] = np.nan
    c = np.log(b.price)
    r = c.diff()
    a = r.abs()
    slow = a.shift().rolling(48).mean().clip(lower=1e-8)
    r1 = (r / slow).clip(-5, 5)
    r4 = (c.diff(4) / (2 * slow)).clip(-5, 5)
    amount = np.log((b.quote / b.prints).where(b.prints > 0))
    prior = amount.shift().rolling(96)
    ticket = ((amount - prior.mean()) / prior.std().replace(0, np.nan)).clip(-3, 3)
    vol = np.log(a.rolling(8).mean().clip(lower=1e-8)
                 / a.shift(8).rolling(48).mean().clip(lower=1e-8)).clip(-2, 2)
    target = b.price.shift(-1) / b.price - 1
    return pd.DataFrame(dict(r1=r1, r4=r4, ticket=ticket, vol=vol, rt=r1*ticket,
                             rv=r1*vol, tv=ticket*vol, rtv=r1*ticket*vol, target=target,
                             target_at=b.index+STEP)).dropna()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def forecast(train, test, cols):
    size = train.groupby("pair").target.transform("size").to_numpy()
    weight = 1 / size
    weight /= weight.sum()
    x = train[cols].to_numpy()
    u = (x * weight[:, None]).sum(axis=0)
    s = np.sqrt(((x - u)**2 * weight[:, None]).sum(axis=0)).clip(1e-10)
    x = np.column_stack((np.ones(len(x)), (x - u) / s))
    reg = np.diag([0.] + [L2] * len(cols))
    y = (train.target.to_numpy() > 0).astype(float)
    beta = np.zeros(x.shape[1])
    for _ in range(30):
        p = sigmoid(x @ beta)
        diff = np.linalg.solve(x.T @ (x * (weight * p * (1 - p))[:,None]) + reg,
                               x.T @ (weight * (p - y)) + reg @ beta)
        beta -= diff
        if np.max(np.abs(diff)) < 1e-9:
            break
    else:
        raise ValueError("Fixed logistic solver did not converge")
    return sigmoid(beta[0] + ((test[cols].to_numpy() - u) / s) @ beta[1:])


def replay(rows):
    output = []
    for start in MONTHS[12:]:
        end = start + pd.offsets.MonthBegin(1)
        train = rows[rows.target_at < start]
        test = rows[(rows.index >= start) & (rows.target_at < end)]
        if set(train.pair) != set(PAIRS) or set(test.pair) != set(PAIRS):
            raise ValueError(f"Unpaired training or test month: {start}")
        out = test[["pair", "target", "r1"]].copy()
        out["base"] = forecast(train, test, BASE)
        out["plus"] = forecast(train, test, ALT)
        output.append(out)
    return pd.concat(output)


def summarize(d, label):
    y = d.target.gt(0).to_numpy()
    p, b = d.plus.to_numpy(), d.base.to_numpy()
    diff = float(((p-y)**2-(b-y)**2).mean())
    pick = np.where(p >= .60, 1, np.where(p <= .40, -1, 0))
    called = pick != 0
    actual = np.sign(d.target.to_numpy())
    print(f"{label}: n={len(d)}, Brier {((b-y)**2).mean():.8f}->{((p-y)**2).mean():.8f}, "
          f"calls={called.sum()} ({called.mean():.3%})", flush=True)
    if not called.any():
        return False
    y = actual[called]
    hit = y == pick[called]
    base_hit = y == np.where(b[called] > .5, 1, -1)
    rev_hit = y == -np.sign(d.r1.to_numpy()[called])
    # Do not credit a reversal or any model for predicting a flat.
    rev_hit &= y != 0
    m = pd.DataFrame({"n":1,"hit":hit,"base":base_hit,"reverse":rev_hit}, index=d.index[called])
    w = m.resample("W-MON", label="left", closed="left").sum()
    active_weeks = (w.n > 0).sum()
    values = w.to_numpy()
    n = len(values)
    sample = np.random.default_rng(456).integers(n, size=(5000,n))
    sums = values[sample].sum(axis=1)
    sums = sums[sums[:,0] > 0]
    stats = np.column_stack((sums[:,1],sums[:,1]-sums[:,2],sums[:,1]-sums[:,3])) / sums[:,:1]
    lo, hi = np.quantile(stats, [.025,.975], axis=0)
    upfrac = (pick[called] > 0).mean()
    print(f"  active UTC weeks {active_weeks}; up fraction {upfrac:.3%}; selected accuracy "
          f"{hit.mean():.3%} vs same-call baseline {base_hit.mean():.3%}, reversal {rev_hit.mean():.3%}, "
          f"always-up {(y>0).mean():.3%}, always-down {(y<0).mean():.3%}; CI lower {lo}", flush=True)
    return bool(called.mean() >= .05 and called.sum() >= 200 and active_weeks >= 12
                and .1 <= upfrac <= .9 and lo[0] >= .60 and lo[1] > 0 and lo[2] > 0 and diff < 0)


def main():
    rows = []
    for pair in PAIRS:
        b = features(read_minutes(pair)).assign(pair=pair)
        print(f"{pair}: feature-complete {len(b)} closes from {b.index.min()} to {b.index.max()}",
              flush=True)
        rows.append(b)
    d = replay(pd.concat(rows).sort_index(kind="stable"))
    for pair in PAIRS:
        good = summarize(d[d.pair == pair], pair)
        if pair == "JUPUSDT":
            print("JUP gate:", "MET (development only)" if good else "NOT MET", flush=True)
    print("Single fixed candidate; zero traded trials; no holdout data.", flush=True)


if __name__ == "__main__":
    main()
