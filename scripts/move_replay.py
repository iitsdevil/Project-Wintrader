"""Chronological replay of moves-2. Compare all candidates on identical origins."""

from pathlib import Path

import numpy as np
import pandas as pd
from flow_replay import CFG, aggregate, minutes

from wintrader import moves, pulse
from wintrader.holdout import guard_development

OUT = Path("reports/moves")


def replay(bars, btc, step):
    guard_development(bars.index, CFG)
    frames = []
    for i in range(0, len(bars), 150000):
        chunk = bars.iloc[max(0, i - moves.HISTORY) : i + 150000]
        pred = moves.predict(chunk, None if btc is None else btc.reindex(chunk.index))
        frames.append(pred.loc[bars.index[i] :])
    f = pd.concat(frames)
    f["target"] = f.index + pd.Timedelta(seconds=step)
    f["outcome"] = bars.close.shift(-1).reindex(f.index)
    f["return"] = f.outcome / f.price - 1
    f["observed"] = moves.labels(f["return"])
    f["breakout"] = (f.outcome > f.ceiling) | (f.outcome < f.floor)
    f.index.name = "origin"
    return f.dropna()


def score(f, pair, h, period):
    y = f.observed.to_numpy(dtype=int)
    actual = np.eye(3)[y]
    for model in ["base", "regime", "btc", "blend"]:
        prefix = "" if model == "blend" else model + "_"
        if prefix + "up" not in f:
            continue
        p = f[[prefix + k for k in moves.CLASSES]].to_numpy()
        call = p.argmax(axis=1)
        brier = ((p - actual) ** 2).sum(axis=1)
        recall = [(call[y == i] == i).mean() if (y == i).any() else np.nan for i in range(3)]
        longs = call == 2
        yield dict(
            pair=pair,
            h=h,
            period=period,
            model=model,
            n=len(f),
            accuracy=(call == y).mean(),
            inside_only=(y == 1).mean(),
            balanced=np.mean(recall),
            recall_down=recall[0],
            recall_inside=recall[1],
            recall_up=recall[2],
            brier=brier.mean(),
            breakout_brier=((f.break_rate - f.breakout.astype(float)) ** 2).mean(),
            breakout_frequency=f.breakout.mean(),
            longs=longs.sum(),
            coverage=longs.mean(),
            net_bp=(f["return"][longs].mean() - pulse.COST) * 10000,
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair in ["BTCUSDT", "SOLUSDT", "JUPUSDT"]:
        raw = minutes(pair)
        for h, step in pulse.STEPS.items():
            bars = aggregate(raw, step)[["close", "volume", "high", "low"]]
            cache = OUT / f"leader-{h}.parquet"
            if pair == "BTCUSDT":
                bars[["close"]].to_parquet(cache)
                leader = None
            else:
                leader = pd.read_parquet(cache).close
            f = replay(bars, leader, step)
            f.to_parquet(OUT / f"{moves.VERSION}-{pair}-{h}.parquet")
            for period, group in [("all", f), *f.groupby(f.index.year)]:
                rows.extend(score(group, pair, h, period))
            print(pair, h, len(f), flush=True)
            del f
    pd.DataFrame(rows).to_csv("results/moves.csv", index=False, float_format="%.9f")
