"""Fixed first-retest rules. Every input is indexed at its close."""

from pathlib import Path

import direction_replay as d
import numpy as np
import pandas as pd

PARENT = {"1m": "5min", "5m": "15min", "15m": "1h", "1h": "4h", "4h": "1D"}
OUT = Path("reports/gap_direction")


def signals(b, h):
    c = b.close
    hi, lo = b.high, b.low
    # Latest confirmed zone only. A newer formation replaces it after the touch test.
    bull = lo > hi.shift(2)
    bear = hi < lo.shift(2)
    formed = bull | bear
    side = pd.Series(np.select([bull, bear], [1, -1], default=0), index=b.index)

    def prior(x):
        return x.where(formed).shift().ffill(limit=19)

    s = prior(side)
    edge = prior(lo.where(bull, hi))
    at = prior(pd.Series(np.arange(len(c)), index=c.index))
    touch = (lo <= edge).where(s == 1, hi >= edge) & s.notna()
    first = touch & ~at.where(touch).duplicated()
    high5 = hi.shift().rolling(5).max()
    low5 = lo.shift().rolling(5).min()
    sweep = ((lo < low5) & (c > low5)).where(s == 1, (hi > high5) & (c < high5))
    bos = pd.Series(
        np.select(
            [c > hi.shift().rolling(20).max(), c < lo.shift().rolling(20).min()], [1, -1], default=0
        ),
        index=c.index,
    )
    structure = bos.replace(0, np.nan).ffill(limit=19) == s
    groups = c.resample(PARENT[h], closed="right", label="right")
    size = int(pd.Timedelta(PARENT[h]).total_seconds() / d.pulse.STEPS[h])
    parent = groups.last().where(groups.count() == size)
    trend = parent.diff(3).where(parent.rolling(4).count() == 4).reindex(c.index, method="ffill")
    valid = b[["high", "low", "close"]].notna().all(axis=1).rolling(41).sum().eq(41) & trend.notna()
    idx = b.index[valid & first]
    return pd.DataFrame(
        dict(
            side=s.loc[idx],
            sweep=sweep.loc[idx],
            structure=structure.loc[idx],
            higher=(s * trend > 0).loc[idx],
            age=np.arange(len(c))[valid & first] - at.loc[idx],
            ret=(c.shift(-1) / c - 1).loc[idx],
            last=c.diff().loc[idx],
        )
    )


def adjust(f, history):
    # Learn residuals in gap-relative coordinates. Never use the current month.
    def key(a):
        return a.sweep.astype(int) + 2 * a.structure + 4 * a.higher

    def month(t):
        return t.year * 12 + t.month

    train = history.loc[
        (history.ret != 0) & (month(history.index) == month(pd.DatetimeIndex(history.target)))
    ]
    residual = (np.sign(train.ret) - train.score) * train.side
    cells = residual.groupby([month(train.index), key(train)]).agg(["sum", "size"])
    grid = pd.MultiIndex.from_product(
        [sorted(set(month(history.index)) | set(month(f.index))), range(8)]
    )
    cells = cells.reindex(grid, fill_value=0)
    prior = cells.groupby(level=1).cumsum() - cells
    offset = prior["sum"] / (prior["size"] + 1000)
    return (
        f.score
        + f.side * offset.reindex(pd.MultiIndex.from_arrays([month(f.index), key(f)])).to_numpy()
    )


def stats(f):
    n = f[["sweep", "structure", "higher"]].sum(axis=1)
    for rule, mask in [
        ("FVG", n >= 0),
        ("Sweep", f.sweep),
        ("Structure", f.structure),
        ("Higher", f.higher),
        ("Two or more", n >= 2),
        ("All three", n == 3),
        ("Adjusted model", n >= 0),
    ]:
        a = f[mask]
        r = a[a.ret != 0]
        pred = a.adjusted if rule == "Adjusted model" else a.side
        right = (pred.loc[r.index] > 0) == (r.ret > 0)
        old = (r.score > 0) == (r.ret > 0)
        diff = right.astype(int) - old.astype(int)
        days = diff.groupby(diff.index.normalize()).agg(["sum", "size"])
        k = len(days)
        se = (
            np.sqrt(k / (k - 1) * ((days["sum"] - diff.mean() * days["size"]) ** 2).sum()) / len(r)
            if k > 1
            else np.nan
        )
        longs = a.ret[pred > 0]
        yield dict(
            rule=rule,
            eligible=len(f),
            calls=len(a),
            flat=len(a) - len(r),
            n=len(r),
            correct=right.sum(),
            old=old.sum(),
            reverse=((r.last <= 0) == (r.ret > 0)).sum(),
            up=(r.ret > 0).sum(),
            days=k,
            se=se,
            longs=len(longs),
            net_bp=(longs.mean() - d.pulse.COST) * 10000,
        )


def run(pair, h, recent):
    b = d.load(pair, h, recent)
    prefix = "recent-check" if recent else "scored"
    ref = pd.read_parquet(d.OUT / f"{prefix}-{pair}-{h}.parquet", columns=["score", "ret", "target"])
    if recent:
        if ref.index.min() <= d.holdout_end(d.CFG) or ref.target.max() > d.END:
            raise ValueError("Window")
    else:
        d.guard_development(pd.DatetimeIndex(ref.target), d.CFG)
    f = signals(b, h).join(ref.rename(columns={"ret": "ret_old"}), how="inner", validate="one_to_one")
    if not np.allclose(f.ret, f.ret_old) or not np.isfinite(f.score).all():
        raise ValueError("Misaligned")
    f["adjusted"] = adjust(f, pd.read_parquet(OUT / f"scored-{pair}-{h}.parquet") if recent else f)
    f.to_parquet(OUT / f"{prefix}-{pair}-{h}.parquet")
    periods = {"recent": f} if recent else {"all": f, **dict(tuple(f.groupby(f.index.year)))}
    for period, part in periods.items():
        for row in stats(part):
            yield dict(pair=pair, h=h, period=str(period), **row)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for pair in d.surge.PAIRS:
        for h in d.pulse.STEPS:
            for recent in [False, True]:
                rows.extend(run(pair, h, recent))
        print(pair, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/gap_direction.csv", index=False)
    df[df.period.isin(["all", "recent"])].to_json(
        "src/wintrader/web/static/confluence.json", orient="records"
    )
