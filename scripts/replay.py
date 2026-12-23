"""Run after minutes.py. Native Binance candles preferred for longer horizons."""

import sys
from pathlib import Path

import pandas as pd

from wintrader.config import load_config
from wintrader.holdout import guard_development, holdout_start
from wintrader.pulse import COST, STEPS, VERSION, estimate

cfg = load_config("configs/default.yaml")
cut = holdout_start(cfg)
out = Path("reports/pulse")
out.mkdir(exist_ok=True, parents=True)


def minutes(pair):
    parts = []
    for file in sorted(Path("data/minutes").glob(f"{pair}-1m-*.zip")):
        df = pd.read_csv(file, header=None, usecols=[0, 4])
        unit = "us" if df.iloc[0, 0] > 10**14 else "ms"
        df.index = pd.to_datetime(df[0], unit=unit, utc=True)
        parts.append(df[4])
    if len(parts) != 74:
        raise ValueError("Run scripts/minutes.py first")
    return pd.concat(parts).sort_index().asfreq("min")


def score(pair, h, step, base):
    dt = pd.Timedelta(seconds=step)
    file = (
        Path(sys.argv[1] if len(sys.argv) > 1 else "data")
        / "ohlcv/binance"
        / (pair[:3] + "-USDT")
        / (h + ".parquet")
    )
    if file.exists() and step >= 900:
        close = pd.read_parquet(
            file, columns=["close"], filters=[("event_time", "<", cut - dt)]
        ).close.asfreq(dt)
        source = "native"
    else:
        groups = base.resample(dt)
        close = groups.last().where(groups.count() == step // 60)
        source = "minutes"
    close.index += dt
    close = close[close.index < cut]
    guard_development(close.index, cfg)
    f = estimate(close)
    f["target"] = f.index + dt
    f["outcome"] = close.shift(-1).reindex(f.index)
    f = f.dropna()
    f.index.name = "origin"
    f.to_parquet(out / f"{VERSION}-{pair}-{h}.parquet")
    r = f.outcome / f.price - 1
    y = r > 0
    buy = f.p > 0.5
    return dict(
        pair=pair,
        h=h,
        source=source,
        start=f.index.min(),
        end=f.target.max(),
        n=len(f),
        coverage=len(f) / (len(close) - 1),
        accuracy=(buy == y).mean(),
        always_up=y.mean(),
        momentum=((f["last"] > 0) == y).mean(),
        reversal=((f["last"] <= 0) == y).mean(),
        brier=((f.p - y) ** 2).mean(),
        band=r.between(f.low, f.high).mean(),
        lean_up_n=buy.sum(),
        gross_bp=r[buy].mean() * 1e4,
        net_bp=(r[buy].mean() - COST) * 1e4,
        buy_coverage=0,
    )


if __name__ == "__main__":
    rows = []
    for pair in ("BTCUSDT", "SOLUSDT"):
        base = minutes(pair)
        for h, step in STEPS.items():
            row = score(pair, h, step, base)
            print(row, flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.8f")
