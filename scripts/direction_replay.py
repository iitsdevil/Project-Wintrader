"""Pooled directional regression, monthly walk-forward, unchanged surge alert set."""

from pathlib import Path

import numpy as np
import pandas as pd
from flow_replay import CFG, CUT

from wintrader import pulse, surge
from wintrader.holdout import guard_development, holdout_end

OUT = Path("reports/direction")
SOURCE = Path("reports/surge")
END = pd.Timestamp("2026-12-14 15:33", tz="UTC")
FREEZE = CUT.replace(day=1)
GATE = 0.10


def load(pair, h, recent):
    if not recent:
        bars = pd.read_parquet(SOURCE / f"{pair}-{h}.parquet")
        guard_development(bars.index, CFG)
    else:
        raw = pd.read_parquet(f"reports/flow/recent-{pair}.parquet").loc[:END]
        if raw.index.min() <= holdout_end(CFG):
            raise ValueError("Locked data")
        step = pulse.STEPS[h]
        g = raw.resample(pd.Timedelta(seconds=step), closed="right", label="right")
        bars = g.agg(dict(close="last", high="max", low="min", volume="sum", buy="sum"))
        bars.loc[g.close.count() != step // 60] = np.nan
    dt = pd.Timedelta(seconds=pulse.STEPS[h])
    if not bars.index.to_series().diff().iloc[1:].eq(dt).all():
        raise ValueError("Irregular grid")
    return bars


def inputs(b):
    r = b.close.pct_change(fill_method=None)
    risk = r.abs().rolling(48).mean().clip(lower=0.00001)
    z = (r / risk).clip(-5, 5)
    flow = (2 * b.buy / b.volume.replace(0, np.nan) - 1).fillna(0)
    loc = ((2 * b.close - b.high - b.low) / (b.high - b.low).replace(0, np.nan)).fillna(0)
    high = (r.abs().rolling(4).mean() > risk).astype(float)
    return pd.DataFrame(
        dict(
            z=z,
            lag=z.shift().fillna(0),
            trend=z.rolling(4, min_periods=1).mean(),
            pressure=flow.rolling(4).mean(),
            flow=flow,
            loc=loc,
            high_z=high * z,
            divergence=z * flow.abs(),
            extreme=z * (z.abs() > 2),
        ),
        index=b.index,
    ).astype("float32")


def design(local, market):
    x = local.copy()
    for key, m in market.items():
        other = m.reindex(x.index)
        for col in ("z", "flow", "loc"):
            x[key + col] = (other[col] - local[col]).fillna(0)
    return x


def accumulate(stats, x, b, step):
    y = np.sign(b.close.shift(-1) - b.close)
    for start, part in x.groupby(pd.Grouper(freq="MS")):
        stop = start + pd.DateOffset(months=1)
        valid = part.dropna()
        valid = valid.loc[valid.index + pd.Timedelta(seconds=step) < stop]
        target = y.reindex(valid.index)
        a = valid.loc[target.abs() == 1].to_numpy(dtype=float)
        v = target[target.abs() == 1].to_numpy(dtype=float)
        if len(v):
            gram, rhs, n = stats.get(start, (0, 0, 0))
            stats[start] = (gram + a.T @ a, rhs + a.T @ v, n + len(v))


def weights(stats, start):
    prior = [s for t, s in stats.items() if start - pd.DateOffset(months=12) <= t < start]
    gram, rhs, n = map(sum, zip(*prior, strict=True))
    return np.linalg.solve(gram + np.eye(len(rhs)) * n * 0.005, rhs)


def score(frame, x, stats, recent):
    if not frame.index.is_unique or not (frame.target > frame.index).all():
        raise ValueError("Invalid replay")
    frame["score"] = np.nan
    for start, part in frame.groupby(pd.Grouper(freq="MS")):
        if part.empty:
            continue
        beta = weights(stats, FREEZE if recent else start)
        frame.loc[part.index, "score"] = x.loc[part.index].to_numpy() @ beta
    if not np.isfinite(frame.score).all():
        raise ValueError("Missing inputs")
    return frame


def metrics(r):
    m = r.loc[r.ret != 0]
    up = m.ret > 0
    right = (m.score > 0) == up
    old = (m.up > m.down) == up
    diff = right.astype(int) - old.astype(int)
    days = diff.groupby(diff.index.normalize()).agg(["sum", "size"])
    k = len(days)
    se = (
        np.sqrt(k / (k - 1) * ((days["sum"] - diff.mean() * days["size"]) ** 2).sum()) / len(m)
        if k > 1
        else np.nan
    )
    big = r.ret.abs().round(12) >= 0.005
    longs = r.ret[r.score > 0]
    return dict(
        n=len(r),
        flat=len(r) - len(m),
        correct=right.sum(),
        accuracy=right.mean(),
        original=old.mean(),
        gain=diff.mean(),
        daily_se=se,
        always_up=up.mean(),
        momentum=((m["last"] > 0) == up).mean(),
        reversal=((m["last"] <= 0) == up).mean(),
        moves=big.sum(),
        size_side=(big & ((r.score > 0) == (r.ret > 0))).mean(),
        original_size_side=(big & ((r.up > r.down) == (r.ret > 0))).mean(),
        longs=len(longs),
        net_bp=10000 * (longs.mean() - pulse.COST),
    )


def evaluate(h):
    stats = {}
    for recent in (False, True):
        market = {p: inputs(load(p, h, recent)) for p in surge.PAIRS[:2]}
        if not recent:
            for p in surge.PAIRS:
                b = load(p, h, False)
                x = design(market[p] if p in market else inputs(b), market)
                accumulate(stats, x, b, pulse.STEPS[h])
                del x, b
        for p in surge.PAIRS:
            prefix = "recent-check" if recent else "scored"
            r = pd.read_parquet(SOURCE / f"{prefix}-{p}-{h}.parquet")
            if recent:
                if r.index.min() <= holdout_end(CFG) or r.target.max() > END:
                    raise ValueError("Unexpected window")
            else:
                guard_development(r.index, CFG)
                guard_development(pd.DatetimeIndex(r.target), CFG)
            b = load(p, h, recent)
            x = design(market[p] if p in market else inputs(b), market)
            if not np.array_equal(b.close.reindex(r.index).values, r.price.values):
                raise ValueError("Origin mismatch")
            score(r, x, stats, recent)
            del b, x
            r[["score", "target", "ret", "watch", "up", "down"]].to_parquet(
                OUT / f"{prefix}-{p}-{h}.parquet"
            )
            periods = {"recent": r} if recent else {"all": r, **dict(tuple(r.groupby("fold")))}
            for period, f in periods.items():
                alerts = f.watch != 1
                for scope, sub in (
                    ("bars", f),
                    ("alerts", f[alerts]),
                    ("selective", f[alerts & (f.score.abs() > GATE)]),
                ):
                    yield dict(
                        pair=p,
                        h=h,
                        period=period,
                        scope=scope,
                        bars=len(f),
                        alerts=alerts.sum(),
                        **metrics(sub),
                    )
            del periods, f, r, sub
        del market


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in reversed(pulse.STEPS):
        rows.extend(evaluate(h))
        pd.DataFrame(rows).to_csv(OUT / "progress.csv", index=False)
        print(h, flush=True)
    pd.DataFrame(rows).to_csv("results/direction.csv", index=False, float_format="%.8f")
