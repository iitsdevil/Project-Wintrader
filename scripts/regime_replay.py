"""Monthly calibration against the same stored predictions and outcomes."""

from pathlib import Path

import direction_replay as d
import numpy as np
import pandas as pd
from futures_replay import factors

from wintrader import market_state

OUT = Path("reports/regime")


def month(t):
    return t.year * 12 + t.month


def prior(f):
    # Separate cells for each state and each score direction/strength.
    cell = f.state * 4 + 2 * (f.base > 0) + (f.base.abs() > 0.1)
    m = month(f.index)
    use = (~f.recent) & (month(pd.DatetimeIndex(f.target)) == m)
    a = f.loc[use, ["ret", "base"]].copy()
    a["res"] = (np.sign(a.ret) - a.base).where(a.ret != 0, 0)
    a["square"] = a.ret**2
    a["nonflat"] = (a.ret != 0).astype(int)
    a["n"] = 1
    sums = a.groupby([m[use], cell.loc[use]]).sum()
    grid = pd.MultiIndex.from_product([sorted(set(m)), range(20)])
    sums = sums.reindex(grid, fill_value=0)
    past = sums.groupby(level=1).cumsum() - sums
    p = past.reindex(pd.MultiIndex.from_arrays([m, cell])).set_axis(f.index)
    n = p.n.clip(lower=1)
    mean = p.ret / n
    se = ((p.square / n - mean**2).clip(lower=0) / n) ** 0.5
    return pd.DataFrame(
        dict(
            score=f.base + p.res / (p.nonflat + 500),
            gate=(p.n >= 100) & (mean - se > d.pulse.COST),
            count=p.n,
            expect=mean,
        )
    )


def load(pair, h, recent, liquidations=None):
    prefix = "recent-check" if recent else "scored"
    r = pd.read_parquet(d.OUT / f"{prefix}-{pair}-{h}.parquet", columns=["score", "target", "ret"])
    if recent:
        if r.index.min() <= d.holdout_end(d.CFG) or r.target.max() > d.END:
            raise ValueError("window")
    else:
        d.guard_development(pd.DatetimeIndex(r.target), d.CFG)
    g = pd.read_parquet(f"reports/gap_direction/{prefix}-{pair}-{h}.parquet", columns=["adjusted"])
    r["base"] = g.adjusted.reindex(r.index).fillna(r.pop("score"))
    r["recent"] = recent
    r["futures"] = False
    r["state"] = market_state.detect(d.load(pair, h, recent).close).state
    r = r.dropna().copy()
    if not recent:
        for year in [2024, 2025]:
            if year == 2024 and pair == "JUPUSDT":
                continue
            q = pd.read_parquet(f"reports/futures/{pair}-{h}-{year}.parquet")
            ix = r.index.intersection(q.index)
            if not np.allclose(r.loc[ix, "ret"], q.loc[ix, "ret"]):
                raise ValueError("alignment")
            r.loc[ix, "base"] = q.loc[ix, "All" if year == 2024 else "Both"]
            r.loc[ix, "futures"] = True
            if year == 2024:
                events = liquidations.reindex(r.index)
                burst = r.index[events.abs() >= 10]
                r.loc[burst, "state"] = 4
    return r


def stats(f):
    valid = f[f.ret != 0]
    up = valid.ret > 0
    old = (valid.base > 0) == up
    right = (valid.score > 0) == up
    diff = right.astype(int) - old.astype(int)
    days = diff.groupby(diff.index.normalize()).agg(["sum", "size"])
    k = len(days)
    se = (
        np.sqrt(k / (k - 1) * ((days["sum"] - diff.mean() * days["size"]) ** 2).sum()) / len(valid)
        if k > 1
        else np.nan
    )
    result = dict(
        bars=len(f), n=len(valid), original=old.sum(), correct=right.sum(), up=up.sum(), daily_se=se
    )
    for name, mask in [
        ("base", f.base > 0),
        ("model", f.score > 0),
        ("filter", (f.score > 0) & f.gate),
    ]:
        ret = f.ret[mask]
        net = ret - d.pulse.COST
        result[name + "_calls"] = len(ret)
        result[name + "_net"] = net.sum() * 10000
        result[name + "_wins"] = (net > 0).sum()
    return result


def run(pair, h, liquidations):
    f = pd.concat([load(pair, h, False, liquidations), load(pair, h, True)])
    f = f.join(prior(f))
    f.to_parquet(OUT / f"{pair}-{h}.parquet")
    for period, r in [
        ("development", f[~f.recent]),
        ("recent", f[f.recent]),
        ("futures", f[f.futures]),
    ]:
        for state, part in [("All", r)] + [
            (market_state.NAMES[int(i)], a) for i, a in r.groupby("state")
        ]:
            yield dict(pair=pair, h=h, period=period, state=state, **stats(part))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for pair in d.surge.PAIRS:
        liquidations = (
            factors(
                pair, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-04-01", tz="UTC"), True
            ).liquidations
            if pair != "JUPUSDT"
            else None
        )
        for h in reversed(d.pulse.STEPS):
            rows.extend(run(pair, h, liquidations))
            print(pair, h, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/regime.csv", index=False)
    df.to_json("src/wintrader/web/static/regime.json", orient="records")
