"""Past-only regime test of long calls after friction."""

from pathlib import Path

import direction_replay as d
import numpy as np
import pandas as pd

OUT = Path("reports/edge")


def regime(b):
    hi = b.high.shift().rolling(20).max()
    lo = b.low.shift().rolling(20).min()
    r = b.close.pct_change(fill_method=None).abs()
    fast = r.rolling(4).mean() > r.rolling(48).mean()
    return (
        pd.Series(
            np.select([b.close > hi, b.close < lo, b.high > hi, b.low < lo], [1, 2, 3, 4], default=0),
            index=b.index,
        )
        + 5 * fast
    )


def prepare(pair, h, recent):
    name = "recent-check" if recent else "scored"
    f = pd.read_parquet(
        d.OUT / f"{name}-{pair}-{h}.parquet", columns=["score", "ret", "target", "watch"]
    )
    if recent:
        if f.index.min() <= d.holdout_end(d.CFG) or f.target.max() > d.END:
            raise ValueError("Window")
    else:
        d.guard_development(pd.DatetimeIndex(f.target), d.CFG)
    b = d.load(pair, h, recent)
    if not np.allclose(f.ret, b.close.shift(-1).reindex(f.index) / b.close.reindex(f.index) - 1):
        raise ValueError("Returns")
    f["group"] = regime(b).loc[f.index] + 10 * (f.score > d.GATE) + 20 * (f.watch != 1)
    return f


def estimate(hist, test):
    # Only completed previous months. Exclude targets crossing month end.
    month = hist.index.year * 12 + hist.index.month
    valid = (hist.score > 0) & (month == hist.target.dt.year * 12 + hist.target.dt.month)
    pool = hist.loc[valid, ["group", "ret"]].copy()
    pool["month"] = month[valid]
    pool["square"] = pool.ret**2
    sums = pool.groupby(["month", "group"]).agg(
        n=("ret", "size"), total=("ret", "sum"), sq=("square", "sum")
    )
    dates = test.index.year * 12 + test.index.month
    grid = pd.MultiIndex.from_product(
        [sorted(set(month) | set(dates)), range(40)], names=["month", "group"]
    )
    rows = sums.reindex(grid, fill_value=0)
    prior = rows.groupby(level=1).cumsum() - rows
    a = prior.reindex(pd.MultiIndex.from_arrays([dates, test.group])).set_axis(test.index)
    n = a.n.replace(0, np.nan)
    mean = a.total / n
    se = ((a.sq / n - mean**2).clip(lower=0) / n) ** 0.5
    return pd.DataFrame(
        dict(
            history=a.n,
            mean=mean,
            se=se,
            enter=(test.score > 0) & (n >= 100) & (mean - se > d.pulse.COST),
        )
    )


def evaluate(pair, h):
    hist = prepare(pair, h, False)
    for period, f in [("all", hist), ("recent", prepare(pair, h, True))]:
        out = estimate(hist, f)
        f = f.join(out)
        f.to_parquet(OUT / f"{pair}-{h}-{period}.parquet")
        for rule, mask in [("positive", f.score > 0), ("edge", f.enter)]:
            r = f.ret[mask]
            net = r - d.pulse.COST
            equity = (1 + net).cumprod()
            yield dict(
                pair=pair,
                h=h,
                period=period,
                rule=rule,
                bars=len(f),
                calls=len(r),
                coverage=len(r) / len(f),
                up=(r > 0).mean(),
                wins=(net > 0).mean(),
                net_bp=net.mean() * 10000,
                stress_bp=net.mean() * 10000 - 10,
                drawdown=(equity / equity.cummax().clip(lower=1) - 1).min(),
                total=equity.iloc[-1] - 1 if len(r) else np.nan,
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for h in reversed(d.pulse.STEPS):
        for pair in d.surge.PAIRS:
            rows.extend(evaluate(pair, h))
            print(pair, h, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "progress.csv", index=False)
    pd.DataFrame(rows).to_csv("results/edge.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows).to_json("src/wintrader/web/static/edge.json", orient="records")
