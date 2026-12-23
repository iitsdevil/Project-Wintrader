"""Frozen discovery-only JUP 1h crowded-positioning reversal (December 2025).

Run locally: python -B scripts/jup_crowded_reversal_1h.py [--self-test]
Existing Binance 5m USD-M metrics ZIPs plus immutable pre-lock JUP spot
minute archives only. No downloads, orders, model writes or live changes.

One rule, no search. Define g = log(top traders' long-short position ratio)
minus log(top traders' long-short account ratio). Freeze one 90th percentile
absolute-g threshold on Oct-Nov BTC+SOL hourly samples, equally scheduled,
never on evaluation JUP. Give metrics 6 minutes to become available and
expire them at the next 5-minute update slot. At UTC hour T use exactly the
T-10m metrics observation; T-5m is still unavailable and older is stale.
Require crowd sign(g) to match the raw position ratio's sign relative to 1.
Use only spot closes <= T-1m. If past hour progress in the crowd direction
is <= 25% of the positive preceding hour's progress, call the opposite
direction. Same frozen arithmetic both ways; missing input abstains.

Report JUP December vs exact close(T+1h) vs close(T); last issue whose target
touches January 1 is not eligible. Coverage uses all 744 scheduled hours,
including that excluded issue. Report strict flats-as-misses. Same calls
compared with latest own-hour reversal, continuation, and a fixed always-
non-up predictor. The earlier pooled score has a different information
cutoff (bar closing at T), so it is not a matched comparator and is omitted.
Require actual supported >=65% only with >=200 settled
calls, >=5% coverage, >=12 active UTC weeks, week-cluster lower accuracy
>=65% and paired gain lower bound >0 versus all stated comparators. This
single month can never qualify; its result is development discovery only.
The archived timing is a conservative assumption, not receipt telemetry.
Zero traded trials; no position or order evaluation.
"""

import argparse
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

TRAIN_FIRST = pd.Timestamp("2025-10-01", tz="UTC")
TEST_FIRST = pd.Timestamp("2025-12-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
MIN = pd.Timedelta(minutes=1)
HOUR = pd.Timedelta(hours=1)
A = "count_toptrader_long_short_ratio"
P = "sum_toptrader_long_short_ratio"


def archive_day(asset: str, day: pd.Timestamp) -> Path:
    if (
        asset not in ("BTCUSDT", "SOLUSDT", "JUPUSDT")
        or not TRAIN_FIRST <= day < STOP or day != day.normalize()
    ):
        raise ValueError("Futures date outside locked test whitelist")
    return Path("data", "futures_check", f"{asset}-metrics-{day:%Y-%m-%d}.zip")


def metrics(asset: str, start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    out = []
    for day in pd.date_range(start, stop, freq="D", inclusive="left"):
        path = archive_day(asset, day)
        sidecar = path.with_suffix(".sha256")
        if not path.is_file() or path.is_symlink() or sidecar.is_symlink():
            raise ValueError(f"Missing or symlinked archive: {path.name}")
        if path.stat().st_size > 2_000_000 or sidecar.stat().st_size > 120:
            raise ValueError(f"Unbounded input: {path.name}")
        raw = path.read_bytes()
        digest = sidecar.read_text(encoding="ascii").strip().lower()
        if not re.fullmatch("[0-9a-f]{64}", digest) or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Archive hash mismatch: {path.name}")
        with ZipFile(io.BytesIO(raw)) as zipped:
            entries = zipped.infolist()
            if len(entries) != 1 or not 0 < entries[0].file_size <= 2_000_000:
                raise ValueError(f"Invalid bounded CSV member: {path.name}")
            with zipped.open(entries[0]) as member:
                d = pd.read_csv(member, usecols=["create_time", "symbol", A, P])
        stamp = pd.DatetimeIndex(pd.to_datetime(d.pop("create_time"), utc=True, format="mixed"))
        if (d.empty or not d.pop("symbol").eq(asset).all() or stamp.hasnans
            or not stamp.is_unique
            or stamp.min() < day or stamp.max() >= day + pd.Timedelta(days=1)
            or not stamp.floor("5min").equals(stamp)):
            raise ValueError(f"Invalid metric keys for {path.name}")
        d.index = stamp
        d = d.sort_index()  # Official per-day files are not physically ordered.
        ratios = d[[A, P]].where(lambda x: np.isfinite(x) & (x > 0))
        pos = np.log(ratios[P])
        out.append(pd.DataFrame({"gap": pos - np.log(ratios[A]), "position": pos}))
    return pd.concat(out)


def available_at(series: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.DataFrame:
    if not origins.floor("h").equals(origins):
        raise ValueError("Only whole UTC hour origins allowed")
    forecast = (origins - 6 * MIN).floor("5min")
    if not ((origins >= forecast + 6 * MIN) & (origins < forecast + 11 * MIN)).all():
        raise ValueError("Metrics publication-lag violation")
    out = series.reindex(forecast)
    out.index = origins
    return out


def learned_cutoff() -> float:
    origins = pd.date_range(TRAIN_FIRST, TEST_FIRST, freq="h", inclusive="left")
    values = []
    for symbol in ("BTCUSDT", "SOLUSDT"):
        usable = available_at(metrics(symbol, TRAIN_FIRST, TEST_FIRST), origins).gap.dropna()
        if len(usable) / len(origins) < 0.90:
            raise ValueError(f"Not enough earlier metric samples for {symbol}")
        print(f"Prior threshold source {symbol}: {len(usable)}/{len(origins)}")
        values.append(usable.abs().rename(symbol))
    matched = pd.concat(values, axis=1).dropna()
    if len(matched) / len(origins) < 0.90:
        raise ValueError("Not enough matched earlier threshold samples")
    return float(np.quantile(matched.to_numpy().ravel(), 0.90))


def spot() -> pd.Series:
    chunks = []
    # November supplies only past-price warm-up; no JUP target is tuned or fitted.
    for month in ("2025-11", "2025-12"):
        first = pd.Timestamp(f"{month}-01", tz="UTC")
        stop = first + pd.offsets.MonthBegin()
        path = Path("data/minutes") / f"JUPUSDT-1m-{month}.zip"
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 20_000_000:
            raise ValueError(f"Invalid spot archive: {path.name}")
        d = pd.read_csv(path, header=None, usecols=[0, 4])
        stamp = pd.DatetimeIndex(pd.to_datetime(d.pop(0), utc=True, unit="us"))
        if (d.empty or stamp.hasnans or not stamp.is_unique
            or not stamp.is_monotonic_increasing
            or stamp.min() < first or stamp.max() >= stop
            or not stamp.floor("min").equals(stamp)):
            raise ValueError(f"Invalid spot minute keys: {path.name}")
        c = pd.Series(d[4].to_numpy(dtype=float), index=stamp + MIN)
        chunks.append(c.where(np.isfinite(c) & (c > 0)))
    c = pd.concat(chunks)
    return c[c.index < STOP].asfreq("min")


def price_features(close: pd.Series, t: pd.DatetimeIndex) -> pd.DataFrame:
    # Exactly the last 121 minute-close stamps must be observed; no bridges.
    close = close.asfreq("min")
    seen = close.rolling(121).count().eq(121)
    last = t - MIN
    a = np.log(close.reindex(last).to_numpy())
    b = np.log(close.reindex(last - HOUR).to_numpy())
    c = np.log(close.reindex(last - 2 * HOUR).to_numpy())
    x = pd.DataFrame({"recent": a - b, "prior": b - c}, index=t)
    x.loc[~seen.reindex(last, fill_value=False).to_numpy()] = np.nan
    return x


def direction(position, gap, recent, prior, threshold: float) -> np.ndarray:
    sign = np.sign(gap)
    accept = ((np.abs(gap) >= threshold) & (sign != 0) & (sign == np.sign(position))
              & (sign * prior > 0) & (sign * recent <= 0.25 * sign * prior))
    return np.where(accept, -sign, 0).astype(int)


def settlement(close: pd.Series, t: pd.DatetimeIndex) -> pd.Series:
    close = close.asfreq("min")
    labels = close.reindex(t + HOUR).to_numpy() - close.reindex(t).to_numpy()
    support = close.rolling(61).count().eq(61).reindex(t + HOUR, fill_value=False)
    return pd.Series(np.sign(labels), index=t).where(support.to_numpy() & (t + HOUR < STOP))


def main() -> None:
    cutoff = learned_cutoff()
    t = pd.date_range(TEST_FIRST, STOP, freq="h", inclusive="left")
    crowded = available_at(metrics("JUPUSDT", TEST_FIRST, STOP), t)
    close = spot()
    r = price_features(close, t)
    raw = direction(crowded.position, crowded.gap, r.recent, r.prior, cutoff)
    issued = (raw != 0) & (t + HOUR < STOP)
    origins = t[issued]
    realized = settlement(close, origins)
    valid = realized.notna().to_numpy()
    settled_origins = origins[valid]
    y = realized.to_numpy()[valid].astype(int)
    pred = raw[issued][valid]
    prior = np.sign(r.loc[settled_origins, "recent"].to_numpy()).astype(int)
    # Feature-only attrition; inspecting these masks does not inspect outcomes
    # or change the frozen cutoff, alignment rule or stall definition.
    in_range = t + HOUR < STOP
    valid = in_range & np.isfinite(crowded.gap) & np.isfinite(crowded.position) \
        & np.isfinite(r.recent) & np.isfinite(r.prior)
    large = valid & (crowded.gap.abs() >= cutoff)
    lean = large & (np.sign(crowded.gap) == np.sign(crowded.position)) & (crowded.gap != 0)
    prior_with_crowd = lean & (np.sign(crowded.gap) * r.prior > 0)
    print(f"JUP feature-only: {int(valid.sum())} complete, {int(large.sum())} reach cutoff, "
          f"{int(lean.sum())} position-lean aligned, {int(prior_with_crowd.sum())} "
          "preceding-hour trend aligned, before final stall condition.")
    if valid.any():
        print(f"Observed JUP max absolute gap (diagnostic only): {crowded.gap[valid].abs().max():.8f}")
    print(f"BTC/SOL prior cutoff |log position-account gap|: {cutoff:.8f}")
    print("JUP:", len(t), "scheduled hours,",
          int((t + HOUR < STOP).sum()), "target-in-range hours,", int(issued.sum()), "issued,",
          f"{issued.mean():.2%} coverage,", len(y), "settled,",
          f"up calls {(raw[issued] > 0).sum()}, down calls {(raw[issued] < 0).sum()}")
    if not len(y):
        print("No settled calls. No accuracy claim.")
        return
    print(f"Actual on settled calls: up={(y>0).sum()}, down={(y<0).sum()}, flats={(y==0).sum()}")
    print("No matched logged/live comparator at the same cutoff; causal price baselines below.")
    comparators = [("own-hour reversal", -prior), ("own-hour continuation", prior),
                   ("always non-up", np.full(len(y), -1))]
    good = (pred == y) & (y != 0)
    week = settled_origins.tz_localize(None).to_period("W-SUN").nunique()
    print(f"Fixed crowded reversal, strict flats miss: {good.sum()}/{len(y)} ({good.mean():.2%}); "
          f"{week} active UTC weeks; non-flat n={(y!=0).sum()}")
    for name, baseline in comparators:
        aligned = (baseline == y) & (y != 0)
        print(f"{name}: {aligned.sum()}/{len(y)} ({aligned.mean():.2%}); matched gain "
              f"{100*(good.mean()-aligned.mean()):+.2f} pp; "
              f"matched wins-only {(good&~aligned).sum()}, losses-only {(aligned&~good).sum()}")
    print(">=65% evidence gate NOT MET: December cannot provide 12 active weeks. No live inference.")


def self_test() -> None:
    t = pd.DatetimeIndex([TEST_FIRST + HOUR])
    source = pd.DataFrame({"gap": [0.4, -9.0], "position": [0.5, -9.0]},
                          index=[t[0] - 10 * MIN, t[0] - 5 * MIN])
    expected = available_at(source, t)
    modified = source.copy()
    modified.loc[t[0] - 5 * MIN, "gap"] = 99
    pd.testing.assert_frame_equal(expected, available_at(modified, t))
    assert expected.gap.iloc[0] == 0.4
    assert available_at(source.drop(t[0] - 10 * MIN), t).gap.isna().all()
    assert direction(np.array([.4, -.4, .4]), np.array([.3, -.3, .3]),
                     np.array([.002, -.002, .006]), np.array([.02, -.02, .02]), .2).tolist() == [-1, 1, 0]
    idx = pd.date_range(t[0] - 140 * MIN, t[0] + HOUR, freq="min")
    close = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
    shifted = close.copy()
    shifted.loc[t[0]:] = 20
    pd.testing.assert_frame_equal(price_features(close, t), price_features(shifted, t))
    assert price_features(close.drop(t[0] - 30*MIN), t).recent.isna().all()
    assert settlement(close, t).iloc[0] == 1 and settlement(shifted, t).iloc[0] == 0
    assert settlement(close.drop(t[0] + 30 * MIN), t).isna().all()
    try:
        archive_day("JUPUSDT", pd.Timestamp("2026-05-01", tz="UTC"))
    except ValueError:
        pass
    else:
        raise AssertionError("Locked date admitted")
    print("Synthetic: 6-minute availability, stale rejection, symmetric rule, exact future invariance, "
          "flat settlement, gap rejection, and pre-read lock guard passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        main()
