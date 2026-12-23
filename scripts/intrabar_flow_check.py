"""Development-only pooled direction test of intra-bar taker timing.

Run from WinTrader's checkout root:
    python -B scripts/intrabar_flow_check.py

One forecast-quality candidate (zero traded trials). Existing one-minute
BTC/SOL/JUP Binance spot ZIPs from 2024-25 ONLY. No network, model writes,
ledger or order placement. This is a historical archive replay, so candle
arrival order/latency, revisions and actual execution were not observed.

Freeze: at each complete five-minute close, predict the direction of the
subsequent five-minute close. Train a pooled ridge linear probability model
on non-flat examples using coin indicators and standardized baseline inputs
computed only from completed bars. Fixed regularization 0.005, frozen for
each month of 2025 on all earlier completed labels from 2024 onward. The
candidate adds exactly one feature: taker-buy share in minutes 4-5 of the
just-closed bar minus the taker-buy share in minutes 1-2. The baseline uses
5m aggregate taker flow, not the order of its constituent minutes. This
doesn't establish trade-level ordering/queues or cause-price direction.

Brier is paired on non-flat rows; selected hit rate treats flat outcomes as
misses. The sole selective call rule, fixed in advance, is up for p>=0.60,
down for p<=0.40; unselected bars remain in the coverage denominator.
JUP research gate: >=10% coverage, at least 10% of calls each way, lower uncertainty bound >=60% (paired 10,000-replicate bootstrap of UTC
weeks, seed 249), lower paired accuracy advantage over the no-feature model
>0, and lower Brier for JUP. Week resampling preserves within-week dependence
but not all serial dependence. No claim for WinTrader's current production
model; these are two fixed ablation models. An unmet gate closes this exact
candidate unless fresh evidence independently warrants revisiting it.

Result: 314,167 paired origins across all three coins; zero calls at the
predeclared threshold. JUP: 103,951 eligible, 99,820 non-flats, unconditional
hit rate 51.20% baseline -> 51.11% candidate; paired Brier delta +0.00000717.
The gate was NOT MET; there is no selected hit rate with zero calls.
"""

from pathlib import Path

import numpy as np
import pandas as pd

COINS = ("BTC", "SOL", "JUP")
MONTHS = tuple(f"{year}-{m:02d}" for year in (2024, 2025) for m in range(1, 13))
START = pd.Timestamp("2024-01-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
MINUTE = pd.Timedelta(minutes=1)
STEP = 5 * MINUTE
BASE = ["r1", "r4", "r12", "range", "position", "logvol", "flow1", "flow4"]
EXTRA = "timing"
THRESHOLD = 0.60


def monthly(coin: str, month: str) -> pd.DataFrame:
    if coin not in COINS or month not in MONTHS:
        raise ValueError("Outside the frozen development whitelist")
    path = Path("data/minutes") / f"{coin}USDT-1m-{month}.zip"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Archive missing or symlinked: {path}")
    f = pd.read_csv(path, header=None, usecols=[0, 2, 3, 4, 5, 9])
    t = f.pop(0)
    index = pd.DatetimeIndex(pd.to_datetime(t, unit="us" if t.iloc[0] > 10**14 else "ms",
                                           utc=True))
    first = pd.Timestamp(f"{month}-01", tz="UTC")
    if (
        index.hasnans or not index.is_monotonic_increasing or not index.is_unique
        or index.min() < first or index.max() >= first + pd.offsets.MonthBegin(1)
        or not index.floor("min").equals(index)
    ):
        raise ValueError(f"Invalid archive timestamp: {path}")
    f.index = index
    f.columns = ["high", "low", "close", "volume", "buy"]
    valid = np.isfinite(f).all(axis=1) & (f.low > 0) & (f.close >= f.low) & (f.close <= f.high)
    valid &= (f.volume >= 0) & (f.buy >= 0) & (f.buy <= f.volume * (1 + 1e-9))
    f["buy"] = f.buy.clip(upper=f.volume)
    return f.where(valid, other=np.nan)


def features(raw: pd.DataFrame) -> pd.DataFrame:
    if (
        raw.empty or raw.index.tz is None or not raw.index.is_unique
        or not raw.index.is_monotonic_increasing or raw.index.min() < START
        or raw.index.max() >= STOP
    ):
        raise ValueError("Input grid not in the allowed development span")
    bins = {"rule": "5min", "label": "right", "closed": "left"}
    raw = raw.asfreq("min")
    g = raw.resample(**bins)
    b = g.agg(dict(high="max", low="min", close="last", volume="sum", buy="sum"))
    b.loc[g.close.count() != 5] = np.nan
    subminute = raw.index.minute % 5
    early = raw.loc[subminute < 2, ["volume", "buy"]].resample(**bins).sum(min_count=2)
    late = raw.loc[subminute >= 3, ["volume", "buy"]].resample(**bins).sum(min_count=2)
    timing = late.buy / late.volume.where(late.volume > 0)
    timing -= early.buy / early.volume.where(early.volume > 0)
    r = np.log(b.close).diff()
    vol = b.volume.where(b.volume > 0)
    risk = r.abs().rolling(48).mean().clip(lower=1e-5)
    volume_mean = vol.rolling(48).mean()
    width = b.high - b.low
    out = pd.DataFrame({
        "r1": (r / risk).clip(-5, 5),
        "r4": (r.rolling(4).sum() / (risk * 2)).clip(-5, 5),
        "r12": (r.rolling(12).sum() / (risk * np.sqrt(12))).clip(-5, 5),
        "range": (width / b.close / risk).clip(0, 12),
        "position": ((b.close - b.low) / width.where(width > 0)).fillna(0.5),
        "logvol": np.log(vol / volume_mean).clip(-5, 5),
        "flow1": 2 * b.buy / vol - 1,
        "flow4": 2 * b.buy.rolling(4).sum() / vol.rolling(4).sum() - 1,
        EXTRA: timing,
        "last_sign": np.sign(r),
        "next_sign": np.sign(b.close.shift(-1) - b.close),
    })
    out["target_at"] = out.index + STEP
    return out


def model(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str]) -> np.ndarray:
    x = train[inputs].to_numpy()
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(min=1e-10)
    codes = [f"is_{c}" for c in COINS]
    z = np.column_stack([train[codes].to_numpy(), (x - mu) / sd])
    y = (train.next_sign.to_numpy() > 0).astype(float)
    penalty = np.r_[np.zeros(len(codes)), np.full(len(inputs), 0.005 * len(train))]
    beta = np.linalg.solve(z.T @ z + np.diag(penalty), z.T @ y)
    xnew = np.column_stack([test[codes].to_numpy(), (test[inputs].to_numpy() - mu) / sd])
    return np.clip(xnew @ beta, 0.0, 1.0)


def trials(all_rows: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    core = all_rows.dropna()
    for m in MONTHS[12:]:
        start = pd.Timestamp(f"{m}-01", tz="UTC")
        stop = start + pd.offsets.MonthBegin(1)
        train = core[(core.target_at < start) & (core.next_sign != 0)]
        test = core[(core.index >= start) & (core.target_at < stop)]
        if set(train.coin) != set(COINS) or set(test.coin) != set(COINS):
            raise ValueError(f"Missing paired asset rows for {m}")
        result = test[["coin", "next_sign", "last_sign"]].copy()
        result["base"] = model(train, test, BASE)
        result["new"] = model(train, test, [*BASE, EXTRA])
        chunks.append(result)
    return pd.concat(chunks)


def selected_stats(rows: pd.DataFrame, label: str) -> tuple[np.ndarray, np.ndarray, float]:
    sign = rows.next_sign.to_numpy()
    new = rows.new.to_numpy()
    base = rows.base.to_numpy()
    calls = (new >= THRESHOLD) | (new <= 1 - THRESHOLD)
    is_up = new[calls] >= THRESHOLD
    called = np.where(is_up, 1, -1)
    base_sign = np.where(base > 0.5, 1, -1)
    actual = sign[calls]
    hit = (actual == called).astype(int)
    hit_base = (actual == base_sign[calls]).astype(int)
    nonflat = sign != 0
    y = sign[nonflat] > 0
    jup_brier_diff = ((new[nonflat] - y) ** 2 - (base[nonflat] - y) ** 2).mean()
    print(f"{label}: eligible={len(rows)} nonflats={nonflat.sum()} "
          f"unconditional base/new hit={(base_sign[nonflat] == sign[nonflat]).mean():.6f}/"
          f"{(np.where(new[nonflat] > 0.5, 1, -1) == sign[nonflat]).mean():.6f} "
          f"Brier delta={jup_brier_diff:+.8f}")
    if len(hit):
        rev = -rows.last_sign.to_numpy()[calls]
        print(f"  selective n={len(hit)} coverage={calls.mean():.6f} up={is_up.mean():.6f} "
              f"flats={(actual == 0).sum()} hits={hit.sum()} hit={hit.mean():.6f} "
              f"same-call baseline={hit_base.mean():.6f} reversal={(actual == rev).mean():.6f} "
              f"always-up={(actual == 1).mean():.6f} always-down={(actual == -1).mean():.6f}")
    else:
        print("  no calls at the fixed threshold")
    return calls, np.column_stack((hit, hit - hit_base)), jup_brier_diff


def main() -> None:
    data = []
    for coin in COINS:
        raw = pd.concat([monthly(coin, m) for m in MONTHS])
        f = features(raw)
        f["coin"] = coin
        for context in COINS:
            f[f"is_{context}"] = float(coin == context)
        data.append(f)
    result = trials(pd.concat(data).sort_index(kind="stable"))
    for coin in ("Pooled", *COINS):
        rows = result if coin == "Pooled" else result[result.coin == coin]
        calls, scores, diff = selected_stats(rows, coin)
        if coin != "JUP":
            continue
        if not calls.any():
            print("JUP directional >=60% gate: NOT MET")
            break
        columns = ["hit", "advantage"]
        score_df = pd.DataFrame(scores, columns=columns, index=rows.index[calls])
        week = score_df.resample("W-MON", label="left", closed="left").sum()
        week["n"] = score_df["hit"].resample("W-MON", label="left", closed="left").count()
        week = week[week.n > 0]
        count = len(week)
        rs = np.random.default_rng(249).integers(count, size=(10000, count))
        averages = week[columns].to_numpy()[rs].sum(axis=1) / week.n.to_numpy()[rs].sum(axis=1)[:, None]
        ci = np.quantile(averages, [0.025, 0.975], axis=0)
        up_fraction = (rows.new.to_numpy()[calls] >= THRESHOLD).mean()
        print(f"  JUP {count} active UTC weeks; hit CI={ci[:, 0]}; "
              f"same-call advantage CI={ci[:, 1]}")
        success = (calls.mean() >= 0.10 and 0.10 <= up_fraction <= 0.90
                   and ci[0, 0] >= 0.60 and ci[0, 1] > 0 and diff < 0)
        print("JUP directional >=60% gate:", "MET" if success else "NOT MET")
    print("Zero traded trials. Development only. No live promotion.")


if __name__ == "__main__":
    main()
