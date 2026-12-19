"""Offline development-only zero-JUP-fit transfer of hourly variance features.

Run: python -B scripts/jup_variance_transfer.py
Existing BTC/SOL tests in minute_variance_check.py fitted separate models; they
did not test this cross-asset transfer. Freeze both model specs unchanged and
add only original minute-realized-variance feature. Fit once on 2024 aligned
BTC/SOL origins, no JUP fit. Test on 2025 JUP, never read other dates or live or
holdout data. Score on identical complete hours. This measures next-hour
variance (move magnitude), not directional accuracy, intervals, or returns.
No trading, production or ledger changes. Zero traded trials.

Frozen gate: five percent lower mean QLIKE than both the close-only transfer
and persisting the last JUP realized variance, with positive effective data
support (>=95% of possible hours, >=40 UTC weeks). For both contrasts, upper
95% paired UTC-week bootstrap interval must be below zero. Frozen specs,
multiplicity cautions and an already explored development period prohibit
claiming this as forward validation or as beating the production model.

Result: 17,228 BTC/SOL fit rows; 8,759/8,759 JUP test hours in 53 UTC weeks.
Close-only 0.63204690, plus-minute 0.34308078 (45.719% lower), and persistence
0.33545145 (candidate 2.274% worse). Paired 95% interval vs close-only
[-0.67660544, -0.09038401]; vs persistence [-0.05784079, 0.12797545].
The fixed gate was NOT MET. Keep the transferred model unpromoted; use the
cheap latest-hour realized variance as a stronger research baseline.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("scripts").resolve()))
from minute_variance_check import BASE, NEW, fit_score, frame, qlike  # noqa: E402

PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
CAL = pd.Timestamp("2025-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
DATA = Path("data/minutes")


def read_month(pair, start):
    if pair not in PAIRS or start.year not in (2024, 2025):
        raise ValueError("Outside fixed inputs")
    path = DATA / f"{pair}-1m-{start:%Y-%m}.zip"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or linked archive: {path}")
    raw = pd.read_csv(path, header=None, usecols=[0, 4])
    t = pd.DatetimeIndex(pd.to_datetime(raw[0], unit="us" if start.year == 2025 else "ms",
                                       utc=True))
    end = start + pd.offsets.MonthBegin(1)
    if (t.hasnans or not t.is_monotonic_increasing or not t.is_unique
            or t.min() < start or t.max() >= end or t.max() >= STOP
            or not t.floor("min").equals(t)):
        raise ValueError(f"Invalid timestamp range: {path}")
    p = raw[4].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError(f"Invalid close: {path}")
    return pd.Series(p, index=t + pd.Timedelta(minutes=1))


def load(pair):
    # 2024 is needed for JUP's past-only rollups, not for any fitted parameter.
    dates = (pd.date_range("2024-01-01", "2025-12-01", freq="MS", tz="UTC")
             if pair == "JUPUSDT" else
             pd.date_range("2024-01-01", "2024-12-01", freq="MS", tz="UTC"))
    prices = pd.concat([read_month(pair, start) for start in dates])
    # Neither latest train labels nor latest test labels may hit the next boundary.
    limit = STOP if pair == "JUPUSDT" else CAL
    return frame(prices[prices.index < limit]).dropna()


def controls():
    btc, sol = [load(pair) for pair in PAIRS[:2]]
    shared = btc.index.intersection(sol.index)
    tr = pd.concat([btc.loc[shared], sol.loc[shared]])
    if len(shared) < 8000 or not (tr.target_at < CAL).all():
        raise ValueError("Incomplete or noncausal fit source")
    return tr, shared


def evaluate(train, test):
    base = fit_score(train, test, BASE)
    plus = fit_score(train, test, [*BASE, NEW])
    persist = qlike(test.target.to_numpy(), test[NEW].to_numpy())
    d = pd.DataFrame({"base": plus - base, "persistence": plus - persist}, index=test.index)
    g = d.resample("W-MON", label="left", closed="left")
    sums, counts = g.sum().to_numpy(), g.size().to_numpy()
    rng = np.random.default_rng(249)
    chosen = rng.integers(len(counts), size=(10_000, len(counts)))
    avg = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)[:, None]
    lower, upper = np.quantile(avg, [0.025, 0.975], axis=0)
    expected = int((STOP - CAL) / HOUR) - 1
    weeks = int((counts > 0).sum())
    a, b, c = base.mean(), plus.mean(), persist.mean()
    gate = (len(test) >= .95 * expected and weeks >= 40
            and b <= .95 * min(a, c) and (upper < 0).all())
    print(f"JUP matched {len(test)}/{expected}; active weeks {weeks}; fit used no JUP.")
    print(f"QLIKE close-only {a:.8f}; plus-minute {b:.8f}; last-hour persistence {c:.8f}.")
    print(f"Relative gain vs close-only {1-b/a:.3%}; vs persistence {1-b/c:.3%}.")
    print(f"Week-bootstrap paired diff [lower,upper]: vs close-only [{lower[0]:.8f},"
          f"{upper[0]:.8f}]; vs persistence [{lower[1]:.8f},{upper[1]:.8f}].")
    print("Fixed JUP risk-transfer criterion:", "MET" if gate else "NOT MET")
    print("Development only; no direction, trading, live changes or promotion.")


def main():
    train, shared = controls()
    print(f"Training {len(train)} BTC/SOL rows across {len(shared)} paired origins.", flush=True)
    jup = load("JUPUSDT")
    test = jup[(jup.index >= CAL) & (jup.target_at < STOP)]
    evaluate(train, test)


if __name__ == "__main__":
    main()
