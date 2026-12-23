"""Run the frozen JUP crowded-reversal experiment on held December 2025 SOL.

Usage: python -B scripts/sol_crowded_reversal_1h.py [--self-test]
This is a separate chronological discovery check. Earlier BTC and SOL
(October-November 2025) contributed to the previously frozen threshold
0.94357040; this script does not recalibrate or train. Use identical nominal
six-minute metrics availability and one-minute completed-spot cutoff,
exact symmetric 25%-stall rule, and next-one-hour close as the target.
No local data after December 2025, network, trading, or live changes.
One test month cannot satisfy the predeclared 12-active-week evidence floor.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import jup_crowded_reversal_1h as protocol

SYMBOL = "SOLUSDT"
CUTOFF = 0.94357040  # Frozen quoted Oct-Nov BTC/SOL value; never re-fit here.


def spot() -> pd.Series:
    chunks = []
    for month in ("2025-11", "2025-12"):
        first = pd.Timestamp(f"{month}-01", tz="UTC")
        stop = first + pd.offsets.MonthBegin()
        path = Path("data/minutes") / f"{SYMBOL}-1m-{month}.zip"
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 20_000_000:
            raise ValueError(f"Invalid spot archive: {path.name}")
        d = pd.read_csv(path, header=None, usecols=[0, 4])
        stamp = pd.DatetimeIndex(pd.to_datetime(d.pop(0), utc=True, unit="us"))
        if (d.empty or stamp.hasnans or not stamp.is_unique
            or not stamp.is_monotonic_increasing
            or stamp.min() < first or stamp.max() >= stop
            or not stamp.floor("min").equals(stamp)):
            raise ValueError(f"Invalid spot minute keys: {path.name}")
        c = pd.Series(d[4].to_numpy(dtype=float), index=stamp + protocol.MIN)
        chunks.append(c.where(np.isfinite(c) & (c > 0)))
    c = pd.concat(chunks)
    return c[c.index < protocol.STOP].asfreq("min")


def strict_hits(prediction: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    return (prediction == outcome) & (outcome != 0)


def main() -> None:
    t = pd.date_range(protocol.TEST_FIRST, protocol.STOP, freq="h", inclusive="left")
    in_range = t + protocol.HOUR < protocol.STOP
    position = protocol.metrics(SYMBOL, protocol.TEST_FIRST, protocol.STOP)
    crowd = protocol.available_at(position, t)
    close = spot()
    movement = protocol.price_features(close, t)
    calls = protocol.direction(
        crowd.position, crowd.gap, movement.recent, movement.prior, CUTOFF,
    )
    issued = (calls != 0) & in_range
    called_origins = t[issued]
    outcomes = protocol.settlement(close, called_origins)
    valid = outcomes.notna().to_numpy()
    settled_origins = called_origins[valid]
    actual = outcomes.to_numpy()[valid].astype(int)
    candidate = calls[issued][valid]
    previous = np.sign(movement.loc[settled_origins, "recent"].to_numpy()).astype(int)

    features = in_range & np.isfinite(crowd.gap) & np.isfinite(crowd.position) \
        & np.isfinite(movement.recent) & np.isfinite(movement.prior)
    large = features & (crowd.gap.abs() >= CUTOFF)
    lean = large & (np.sign(crowd.gap) == np.sign(crowd.position)) & (crowd.gap != 0)
    trend = lean & (np.sign(crowd.gap) * movement.prior > 0)
    print(f"Fixed prior BTC/SOL |log position-account gap| cutoff: {CUTOFF:.8f}; no refit.")
    print(f"SOL feature-only: {int(features.sum())} complete, {int(large.sum())} reach cutoff, "
          f"{int(lean.sum())} position-lean aligned, {int(trend.sum())} prior trend aligned.")
    print(f"SOL December: {len(t)} scheduled, {int(in_range.sum())} target-in-range, "
          f"{int(issued.sum())} issued ({issued.mean():.2%} coverage), {len(actual)} settled; "
          f"up calls {int((calls[issued] > 0).sum())}, down calls {int((calls[issued] < 0).sum())}.")
    if not len(actual):
        print("No settled calls. No accuracy or comparator result.")
        return
    print(f"Actual on settled calls: up={(actual>0).sum()}, down={(actual<0).sum()}, "
          f"flat={(actual==0).sum()}.")
    good = strict_hits(candidate, actual)
    n_nonflat = int((actual != 0).sum())
    week = settled_origins.tz_localize(None).to_period("W-SUN").nunique()
    print(f"Candidate strict flats miss: {good.sum()}/{len(actual)} ({good.mean():.2%}); "
          f"non-flat n={n_nonflat}; {week} active UTC weeks.")
    for name, baseline in (
        ("same call latest own-hour reversal", -previous),
        ("same call latest own-hour continuation", previous),
        ("same call always non-up", np.full(len(actual), -1)),
    ):
        aligned = strict_hits(baseline, actual)
        print(f"{name}: {aligned.sum()}/{len(actual)} ({aligned.mean():.2%}); "
              f"candidate minus baseline {100*(good.mean()-aligned.mean()):+.2f} pp; "
              f"candidate-only wins {(good&~aligned).sum()}, baseline-only wins {(aligned&~good).sum()}.")
    print("No matched timing-equivalent logged/live comparator. "
          ">=65% evidence gate NOT MET: one month cannot provide 12 active weeks.")


def self_test() -> None:
    protocol.self_test()
    assert CUTOFF == 0.94357040
    assert strict_hits(np.array([1, -1, -1, 0]), np.array([1, -1, 0, 1])).tolist() == [
        True, True, False, False,
    ]
    t = pd.date_range(protocol.TEST_FIRST, protocol.STOP, freq="h", inclusive="left")
    assert len(t) == 744 and int((t + protocol.HOUR < protocol.STOP).sum()) == 743
    print("SOL wrapper regression: fixed cutoff, strict flat misses, and 744/743 clock bounds passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        main()
