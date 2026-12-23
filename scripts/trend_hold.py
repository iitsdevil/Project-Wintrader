"""Exploratory delayed-entry trend holding, no positions across discontinuities."""

from pathlib import Path

import pandas as pd
from flow_replay import CFG

from wintrader import pulse, surge
from wintrader.holdout import guard_development, holdout_end

ROOT = Path("reports/regime")


def trades(f, score):
    # One full bar delay on entry and exit. Reset after missing observations.
    contiguous = f.target.shift().eq(f.index)
    up = f.state.eq(1)
    episode = (~up | ~contiguous).cumsum()
    triggered = up if score == "trend" else up & f[score].gt(0)
    signal = triggered.groupby(episode).cummax() & up
    held = signal.shift(fill_value=False) & contiguous
    entry = held & (~held.shift(fill_value=False) | ~contiguous)
    exit_ = held & (~held.shift(-1, fill_value=False) | ~contiguous.shift(-1, fill_value=False))
    factor = (1 + f.ret.where(held, 0)) * (1 - pulse.COST / 2) ** (
        entry.astype(int) + exit_.astype(int)
    )
    equity = factor.cumprod()
    events = pd.DataFrame(dict(opened=f.index[entry], closed=f.target[exit_].to_numpy()))
    gross = (1 + f.ret[held]).groupby(entry.cumsum()[held]).prod().to_numpy()
    events["gross"] = gross - 1
    events["net"] = gross * (1 - pulse.COST / 2) ** 2 - 1
    events["stress"] = gross * (1 - 0.0015) ** 2 - 1
    return events, dict(
        trades=len(events),
        bars=len(f),
        held=held.sum(),
        wins=(events.net > 0).sum(),
        gross_sum=events.gross.sum(),
        net_sum=events.net.sum(),
        stress_sum=events.stress.sum(),
        total=equity.iloc[-1] - 1,
        drawdown=(equity / equity.cummax().clip(lower=1) - 1).min(),
    )


def replay(pair, h):
    x = pd.read_parquet(ROOT / f"{pair}-{h}.parquet")
    guard_development(pd.DatetimeIndex(x.target[~x.recent]), CFG)
    if x.index[x.recent].min() <= holdout_end(CFG):
        raise ValueError("Locked interval")
    for period, f in [("development", x[~x.recent]), ("recent", x[x.recent])]:
        for score in ["trend", "base", "score"]:
            events, metrics = trades(f, score)
            events.to_parquet(ROOT / f"hold-{pair}-{h}-{period}-{score}.parquet")
            yield dict(pair=pair, h=h, period=period, rule=score, **metrics)


if __name__ == "__main__":
    rows = []
    for p in surge.PAIRS:
        for h in pulse.STEPS:
            rows.extend(replay(p, h))
        print(p, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv("results/trend_hold.csv", index=False)
    result.to_json("src/wintrader/web/static/trend_hold.json", orient="records")
