"""Fixed two-month fit and one-month forward test. Research only."""

from hashlib import sha256
from pathlib import Path

import direction_replay as d
import numpy as np
import pandas as pd
from futures_archive import ROOT

OUT = Path("reports/futures")


def read(file):
    if sha256(file.read_bytes()).hexdigest() != file.with_suffix(".sha256").read_text():
        raise ValueError(file)
    return pd.read_csv(file)


def factors(pair, start, end, liq):
    dates = pd.date_range(start, end, inclusive="left")
    grid = pd.date_range(start, end, freq="min", inclusive="left")

    def files(symbol, kind, days):
        return [ROOT / f"{symbol}-{kind}-{day}.zip" for day in days]

    oi_files = files(pair, "metrics", dates.strftime("%Y-%m-%d"))
    raw = pd.concat([read(f) for f in oi_files if f.exists()])
    raw.index = pd.to_datetime(raw.create_time, utc=True, format="mixed")
    oi = raw.sum_open_interest.sort_index()
    oi = oi[~oi.index.duplicated(keep="last")].where(lambda s: s > 0).reindex(grid[::5])
    funding = pd.concat(
        [read(f) for f in files(pair, "fundingRate", dates[dates.day == 1].strftime("%Y-%m"))]
    )
    funding.index = pd.to_datetime(funding.calc_time, unit="ms", utc=True) + pd.Timedelta(minutes=1)
    funding = funding.sort_index()
    x = pd.DataFrame(index=grid)
    x["oi"] = oi.pct_change(12, fill_method=None).shift(freq="6min").reindex(grid, method="ffill")
    rate = funding.last_funding_rate.reindex(grid, method="ffill")
    expiry = pd.Series(
        funding.index + pd.to_timedelta(funding.funding_interval_hours, unit="h"), index=funding.index
    )
    x["funding"] = rate.where(grid < expiry.reindex(grid, method="ffill"))
    if liq:
        counts = pd.Series(np.nan, index=grid)
        for date, file in zip(
            dates,
            files(pair[:-1] + "_PERP", "liquidationSnapshot", dates.strftime("%Y-%m-%d")),
            strict=True,
        ):
            if not file.exists():
                continue
            events = read(file).drop_duplicates()
            events = events[events.accumulated_fill_quantity > 0]
            stamp = pd.to_datetime(events.time, unit="ms", utc=True).dt.floor("min")
            net = events.side.map({"BUY": 1, "SELL": -1}).groupby(stamp).sum()
            day = grid[(grid >= date) & (grid < date + pd.Timedelta(days=1))]
            counts.loc[day] = net.reindex(day, fill_value=0)
        x["liquidations"] = counts.rolling(60).sum().shift(2)
    return x


def fit(train, test, cols):
    a = train[cols]
    center = a.mean()
    scale = a.std().replace(0, 1)
    x = ((a - center) / scale).clip(-4, 4).to_numpy()
    target = np.sign(train.ret) - train.base
    beta = np.linalg.solve(x.T @ x + np.eye(len(cols)) * len(x) * 0.1, x.T @ target)
    return test.base + ((test[cols] - center) / scale).clip(-4, 4).to_numpy() @ beta


def evaluate(pair, h, start, split, end, x):
    ref = pd.read_parquet(d.OUT / f"scored-{pair}-{h}.parquet", columns=["score", "ret", "target"])
    d.guard_development(pd.DatetimeIndex(ref.target), d.CFG)
    r = ref.loc[(ref.index >= start) & (ref.target < end)].copy()
    gaps = pd.read_parquet(
        "reports/gap_direction/scored-" + pair + "-" + h + ".parquet", columns=["adjusted"]
    )
    r["base"] = gaps.adjusted.reindex(r.index).fillna(r.score)
    eligible = (r.index >= split).sum()
    f = r.join(x).dropna()
    train = f[(f.target < split) & (f.ret != 0)]
    test = f[f.index >= split].copy()
    if train.empty or test.empty:
        raise ValueError((pair, h, "Empty split"))
    models = {"OI": ["oi"], "Funding": ["funding"], "Both": ["oi", "funding"]}
    if "liquidations" in x:
        models.update({"Liquidations": ["liquidations"], "All": list(x.columns)})
    for model, cols in models.items():
        test[model] = fit(train, test, cols)
    test.to_parquet(OUT / f"{pair}-{h}-{split.year}.parquet")
    valid = test[test.ret != 0]
    for model in models:
        up = valid.ret > 0
        right = (valid[model] > 0) == up
        old = (valid.base > 0) == up
        longs = test.ret[test[model] > 0]
        diff = right.astype(int) - old.astype(int)
        days = diff.groupby(diff.index.normalize()).agg(["sum", "size"])
        k = len(days)
        se = (
            np.sqrt(k / (k - 1) * ((days["sum"] - diff.mean() * days["size"]) ** 2).sum())
            / len(valid)
            if k > 1
            else np.nan
        )
        yield dict(
            pair=pair,
            h=h,
            month=split.strftime("%Y-%m"),
            model=model,
            train=len(train),
            eligible=eligible,
            matched=len(test),
            n=len(valid),
            correct=right.sum(),
            original=old.sum(),
            up=up.sum(),
            gain=diff.mean(),
            day_se=se,
            longs=len(longs),
            net_bp=(longs.mean() - d.pulse.COST) * 10000,
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    results = []
    for date in ["2024-01-01", "2025-10-01"]:
        start = pd.Timestamp(date, tz="UTC")
        split = start + pd.DateOffset(months=2)
        end = split + pd.DateOffset(months=1)
        liq = start.year == 2024
        for pair in d.surge.PAIRS[:2] if liq else d.surge.PAIRS:
            x = factors(pair, start, end, liq)
            print(pair, start, x.count().to_dict(), flush=True)
            for h in d.pulse.STEPS:
                results.extend(evaluate(pair, h, start, split, end, x))
    frame = pd.DataFrame(results)
    frame.to_csv("results/futures.csv", index=False)
    frame.to_json("src/wintrader/web/static/futures.json", orient="records")
