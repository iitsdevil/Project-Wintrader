"""One frozen 1h JUP transfer test of aggressive-trade breadth.

Run locally: python -B scripts/jup_aggression_breadth_1h.py
Options: --coverage (no target values evaluated) or --self-test.

A complete UTC hour requires exactly 60 checksum-backed source minutes from the
already-held 2025 Binance spot set. Last completed hourly close T assumed
available at T+1min (no archived arrival telemetry); target next UTC hour's
close (59 minutes remaining at issue), strictly within the following window.
No backfill, network, newer archives, live writes or trading.

Candidate adds one non-price signal to the same 1/4/24h return, trailing
1h-return risk, volume and volume-weighted taker-imbalance baseline:
mean(sign(2*taker_buy_base - total_base_volume) across native minute bars)
minus the corresponding total volume-weighted imbalance. Valid zero-volume
minutes are neutral; unobserved minutes make the hourly frame ineligible.
It measures broad directional activity versus a few large volume minutes,
not buyer identification, print-by-print size or causal market pressure.

Fixed L2 ridge on forward log returns, equally weighting BTC and SOL in
Jan-Sep 2025; never fit JUP. Score JUP Oct-Dec. Direction is sign of the
point prediction, flats miss. No confidence filter. Required >=95% issued
and paired scoring coverage over ALL 2,208 UTC hours, including final
issue whose target is outside the window. Same origin/target rows for
both forecasts; include unchanged price as a separate MAE baseline.
Success requires paired 95% UTC-week bootstrap lower bounds above zero
for BOTH direction and point accuracy gains versus no-feature model,
at least 12 scoring weeks, and lower MAE than unchanged. Development
only. Exactly one extra feature, zero traded trials, no threshold sweeps.
"""

import argparse

import numpy as np
import pandas as pd

from intrabar_flow_check import monthly

TRAIN_FIRST = pd.Timestamp("2025-01-01", tz="UTC")
TEST_FIRST = pd.Timestamp("2025-10-01", tz="UTC")
AFTER = pd.Timestamp("2026-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
BASE = ["r1", "r4", "r24", "risk24", "activity", "weighted"]
ADDED = "breadth_gap"


def hours(minutes: pd.DataFrame) -> pd.DataFrame:
    if minutes.index.tz is None or not minutes.index.is_unique or not minutes.index.is_monotonic_increasing:
        raise ValueError("Timestamp order, uniqueness and UTC required")
    m = minutes.asfreq("min")
    m = m.assign(sign_flow=np.sign(2 * m.buy - m.volume))
    g = m.resample("h", label="right", closed="left")
    h = g.agg(close=("close", "last"), vol=("volume", "sum"),
              buy=("buy", "sum"), breadth=("sign_flow", "mean"))
    full = g[["close", "volume", "buy"]].count().eq(60).all(axis=1)
    h.loc[~full] = np.nan
    logclose = np.log(h.close)
    r = logclose.diff()
    # Only the complete-hour grid is used; no fill to bridge missing hourly bars.
    weighted = (2 * h.buy / h.vol.where(h.vol > 0) - 1).where(h.vol != 0, 0)
    vol = np.log1p(h.vol * h.close)  # log quote-volume proxy
    return pd.DataFrame({
        "close": h.close,
        "r1": r,
        "r4": r.rolling(4).sum(),
        "r24": r.rolling(24).sum(),
        "risk24": r.rolling(24).std(ddof=0),
        "activity": vol - vol.rolling(24).mean(),
        "weighted": weighted,
        ADDED: h.breadth - weighted,
    })


def raw_coin(coin: str, y_m: list[int]) -> pd.DataFrame:
    if coin not in ("BTC", "SOL", "JUP") or any(type(m) is not int or not 1 <= m <= 12 for m in y_m):
        raise ValueError("Unexpected source request")
    return pd.concat([monthly(coin, f"2025-{m:02d}") for m in y_m])


def targets(table: pd.DataFrame) -> pd.Series:
    return np.log(table.close.shift(-1) / table.close)


def fit(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    n = len(train)
    count = train.coin.value_counts()
    if set(count.index) != {"BTC", "SOL"}:
        raise ValueError("Train only on earlier paired BTC/SOL")
    w = train.coin.map(n / (2 * count)).to_numpy()
    tr = train[columns].to_numpy(dtype=float)
    mean = np.average(tr, axis=0, weights=w)
    scale = np.sqrt(np.average((tr - mean) ** 2, axis=0, weights=w)).clip(1e-12)
    a = np.column_stack([np.ones(n), (tr - mean) / scale])
    rhs = a.T @ (w * train.y.to_numpy())
    beta = np.linalg.solve((a.T * w) @ a + np.diag([0]+[0.005*n]*len(columns)), rhs)
    return np.column_stack([np.ones(len(test)), (test[columns].to_numpy() - mean) / scale]) @ beta


def ci_week(differences: pd.DataFrame) -> tuple[int, np.ndarray]:
    g = differences.resample("W-MON", label="left", closed="left")
    weekly = g.sum()
    n = g.size()
    ready = n > 0
    totals, sizes = weekly[ready].to_numpy(), n[ready].to_numpy()
    k = len(totals)
    if k < 2:
        return k, np.full((2, differences.shape[1]), np.nan)
    idx = np.random.default_rng(249).integers(k, size=(10_000, k))
    boot = totals[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None]
    return k, np.quantile(boot, [0.025, 0.975], axis=0)


def main(coverage_only: bool) -> None:
    # September JUP minutes warm indicators only, not any fit.
    jup = hours(raw_coin("JUP", [9, 10, 11, 12]))
    grid = pd.date_range(TEST_FIRST, AFTER, inclusive="left", freq="h")
    data = jup.reindex(grid)
    issued = np.isfinite(data[BASE + [ADDED]]).all(axis=1) & ((grid + HOUR) < AFTER)
    print(f"JUP input coverage: {int(issued.sum())}/{len(grid)} scheduled ({issued.mean():.2%}); "
          f"{int((grid+HOUR<AFTER).sum())} targets in range.", flush=True)
    if coverage_only or issued.mean() < 0.95:
        return
    data["y"] = targets(jup).reindex(grid)
    test = data[issued & data.y.notna()].copy()
    if len(test) / len(grid) < 0.95:
        print(f"INSUFFICIENT paired scoring coverage: {len(test)}/{len(grid)}; no model fit.")
        return
    collected = []
    for coin in ("BTC", "SOL"):
        f = hours(raw_coin(coin, list(range(1, 10))))
        f["y"] = targets(f)
        f["coin"] = coin
        collected.append(f[(f.index >= TRAIN_FIRST) & (f.index + HOUR < TEST_FIRST)].dropna())
    train = pd.concat(collected)
    if not (train.coin.value_counts() >= 5_000).all():
        raise ValueError("Insufficient earlier transfer data")
    print(f"Earlier cohorts BTC/SOL only: {train.coin.value_counts().to_dict()}; no JUP fit.")
    base = fit(train, test, BASE)
    better = fit(train, test, BASE + [ADDED])
    pre = test.y.to_numpy()
    y = np.sign(pre)
    actual = np.exp(pre)
    hit0 = (np.sign(base) == y) & (y != 0)
    hit1 = (np.sign(better) == y) & (y != 0)
    hit_rev = ((-np.sign(test.r1.to_numpy())) == y) & (y != 0)
    e0 = np.abs(np.exp(base) - actual) * 1e4
    e1 = np.abs(np.exp(better) - actual) * 1e4
    unchanged = np.abs(1.0 - actual) * 1e4
    if not all(np.isfinite(x).all() for x in [e0, e1, unchanged]):
        raise ValueError("Invalid prediction scale")
    delta = pd.DataFrame({"dir": hit1.astype(float)-hit0.astype(float), "mae": e0-e1}, index=test.index)
    n_weeks, band = ci_week(delta)
    print(f"Paired {len(test)}/{len(grid)}, UTC weeks {n_weeks}, "
          f"actual up/down/flat = {int((y>0).sum())}/{int((y<0).sum())}/{int((y==0).sum())}")
    print(f"Strict direction base {int(hit0.sum())}/{len(test)} ({hit0.mean():.4%}); "
          f"breadth {int(hit1.sum())}/{len(test)} ({hit1.mean():.4%}); "
          f"same-call reversal {int(hit_rev.sum())}/{len(test)} ({hit_rev.mean():.4%}).")
    print(f"Direction gain pp {100*delta.dir.mean():+.6f}, weekly CI {100*band[:,0]}; "
          f"paired wins-only {int((hit1&~hit0).sum())}, losses-only {int((hit0&~hit1).sum())}.")
    print(f"Relative close MAE bp base {e0.mean():.6f}; breadth {e1.mean():.6f}; "
          f"unchanged {unchanged.mean():.6f}; paired gain {delta.mae.mean():+.6f} CI {band[:,1]}.")
    passed = n_weeks >= 12 and (band[0] > 0).all() and e1.mean() < unchanged.mean()
    print(f"Frozen research gate {'MET' if passed else 'NOT MET'}; no live claim.")


def self_test() -> None:
    idx = pd.date_range("2025-01-01", periods=26*60, freq="min", tz="UTC")
    # 30 low-volume buys, then 30 higher-volume sells per hour.
    buy_side = (idx.minute < 30)
    m = pd.DataFrame({
        "close": np.linspace(100, 110, len(idx)),
        "volume": np.where(buy_side, 1., 3.),
        "buy": np.where(buy_side, 1., 0.),
    }, index=idx)
    f = hours(m)
    issue = idx[25*60]
    assert f.loc[issue, ADDED] == 0.5 and f.loc[issue, "weighted"] == -0.5
    next_minutes = m.copy()
    next_minutes.loc[issue:, ["close", "buy"]] = [200, 0]
    pd.testing.assert_series_equal(f.loc[issue], hours(next_minutes).loc[issue])
    assert targets(f).loc[issue] != targets(hours(next_minutes)).loc[issue]
    assert hours(m.drop(issue - pd.Timedelta(minutes=30))).loc[issue].isna().all()
    zero = m.copy()
    zero.loc[issue-pd.Timedelta(minutes=1), ["volume", "buy"]] = [0, 0]
    assert not np.isnan(hours(zero).loc[issue, ADDED])
    try:
        raw_coin("JUP", [13])
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-set archive selected")
    print("Synthetic breadth arithmetic, exact future invariance, gap rejection, zero-volume and whitelist passed.")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--coverage", action="store_true")
    arg.add_argument("--self-test", action="store_true")
    args = arg.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args.coverage)
