"""Deterministic spaced development replay. Never open the locked period."""

import pandas as pd
from direction_replay import load

from wintrader import projection, pulse, surge


def replay(pair, h):
    bars = load(pair, h, False)
    # Each window matches the live 722-bar refit. Skip gaps.
    rows = []
    for t in range(721, len(bars) - 1, max(1, (len(bars) - 722) // 120)):
        b = bars.iloc[t - 721 : t + 2]
        if b[["high", "low", "close", "volume"]].isna().any().any():
            continue
        p = projection.predict(b.iloc[:-1])
        price = b.close.iloc[-2]
        target = b.close.iloc[-1]
        rows.append(dict(origin=b.index[-2], target=b.index[-1], price=price, outcome=target, **p))
    r = pd.DataFrame(rows)
    r.to_parquet(f"reports/projection-{pair}-{h}.parquet")
    valid = (r.price != r.outcome) & (r.point != r.price)
    return dict(
        pair=pair,
        h=h,
        n=len(r),
        coverage=r.outcome.between(r.lower, r.upper).mean(),
        width=((r.upper - r.lower) / r.price).mean(),
        mae=((r.point - r.outcome).abs() / r.price).mean(),
        unchanged=(r.outcome / r.price - 1).abs().mean(),
        directional=valid.sum(),
        correct=(((r.point - r.price) * (r.outcome - r.price) > 0) & valid).sum(),
    )


if __name__ == "__main__":
    results = []
    for pair in surge.PAIRS:
        for h in pulse.STEPS:
            results.append(replay(pair, h))
        print(pair, flush=True)
    pd.DataFrame(results).to_csv("results/projection_check.csv", index=False)
