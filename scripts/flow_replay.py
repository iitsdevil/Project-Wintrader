"""Run fixed comparisons on complete spot candles, without tuning."""

from pathlib import Path

import numpy as np
import pandas as pd

from wintrader.config import load_config
from wintrader.flow import signals
from wintrader.holdout import guard_development, holdout_start
from wintrader.pulse import COST, STEPS

OUT = Path("reports/flow")
CFG = load_config("configs/default.yaml")
CUT = holdout_start(CFG)
MODELS = ["reference", "flow", "liquidity", "joint"]


def minutes(pair):
    pieces = []
    for file in sorted(Path("data/minutes").glob(pair + "-1m-*.zip")):
        f = pd.read_csv(file, header=None, usecols=[0, 2, 3, 4, 5, 7, 9])
        t = f.pop(0)
        f.index = pd.to_datetime(t, unit="us" if t.iloc[0] > 10**14 else "ms", utc=True)
        f.columns = ["high", "low", "close", "volume", "quote", "buy"]
        pieces.append(f)
    if len(pieces) != (38 if pair == "JUPUSDT" else 74):
        raise ValueError("Run minutes.py first")
    raw = pd.concat(pieces).sort_index().asfreq("min")
    guard_development(raw.index, CFG)
    return raw


def aggregate(raw, step):
    dt = pd.Timedelta(seconds=step)
    if step == 60:
        bars = raw.copy()
    else:
        groups = raw.resample(dt)
        bars = groups.agg(
            dict(high="max", low="min", close="last", volume="sum", quote="sum", buy="sum")
        )
        bars.loc[groups.close.count() != step // 60] = np.nan
    bars.index += dt
    return bars[bars.index < CUT]


def records(bars):
    f = signals(bars)
    f["price"] = bars.close
    f["outcome"] = bars.close.shift(-1)
    f["ret"] = f.outcome / f.price - 1
    f.index.name = "origin"
    return f.dropna()


def evaluate(f, pair, h, period):
    y = f.ret > 0
    for model in MODELS:
        p = f[model]
        for threshold in (0.5, 0.55, 0.60):
            call = (p >= threshold) | (p <= round(1 - threshold, 2))
            buy = (p > 0.5) & call
            correct = (p > 0.5) == y
            ret = f.ret[buy] * 1e4
            daily = ret.resample("D").mean().dropna() if len(ret) else ret
            yield dict(
                pair=pair,
                h=h,
                period=period,
                model=model,
                threshold=threshold,
                eligible=len(f),
                calls=int(call.sum()),
                coverage=call.mean(),
                accuracy=correct[call].mean(),
                always_up=y[call].mean(),
                always_nonup=(~y[call]).mean(),
                reversal=((f["last"] <= 0) == y)[call].mean(),
                brier=((p[call] - y[call]) ** 2).mean(),
                longs=int(buy.sum()),
                long_hit=y[buy].mean(),
                gross_bp=ret.mean(),
                net5_bp=ret.mean() - 5,
                net20_bp=ret.mean() - COST * 10000,
                days=len(daily),
                positive_days=(daily > COST * 10000).mean(),
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for pair in ("BTCUSDT", "SOLUSDT", "JUPUSDT"):
        raw = minutes(pair)
        for h, step in STEPS.items():
            bars = aggregate(raw, step)
            guard_development(bars.index, CFG)
            f = records(bars)
            f["target"] = f.index + pd.Timedelta(seconds=step)
            f.to_parquet(OUT / f"{pair}-{h}.parquet")
            for days in (0, 365, 90, 30, 7, 1):
                sub = f if not days else f[f.index >= CUT - pd.Timedelta(days=days)]
                rows.extend(evaluate(sub, pair, h, str(days) + "d" if days else "all"))
            print(pair, h, len(f), flush=True)
    pd.DataFrame(rows).to_csv("results/flow.csv", index=False, float_format="%.8f")
