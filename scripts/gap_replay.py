"""Closed three-candle gaps. Matched geometry control at earlier timestamps."""

import numpy as np
import pandas as pd
from direction_replay import load

from wintrader import pulse, surge


def outcomes(b, i, near, far, side):
    wick = (b.low if side == 1 else b.high).to_numpy()
    close = b.close.to_numpy()
    first = np.zeros(len(i), dtype=int)
    mid = np.zeros_like(first)
    fill = np.zeros_like(first)
    broken = np.zeros_like(first)
    for k in range(1, 21):
        v = wick[i + k] * side
        for a, flag in [
            (first, v <= near * side),
            (mid, v <= (near + far) * 0.5 * side),
            (fill, v <= far * side),
            (broken, close[i + k] * side < far * side),
        ]:
            a[(a == 0) & flag] = k
    touched = first > 0
    bounced = (close[i + first + 3] - near) * side > 0
    return dict(
        n=len(i),
        touch=int(touched.sum()),
        half=int((mid > 0).sum()),
        filled=int((fill > 0).sum()),
        broken=int((broken > 0).sum()),
        bounce=int((bounced & touched).sum()),
        wait=int(first.sum()),
    )


def replay(b):
    rng = np.random.default_rng(249)
    valid = b[["close", "high", "low"]].notna().all(axis=1)
    ok = valid.rolling(26).sum().shift(-23).eq(26).to_numpy()
    controls = np.flatnonzero(ok)
    for side in (1, -1):
        near, far = (b.low, b.high.shift(2)) if side == 1 else (b.high, b.low.shift(2))
        idx = np.flatnonzero(ok & ((near - far) * side > 0).to_numpy())
        idx = idx[idx >= controls[0] + 24] if len(controls) else idx[:0]
        pos = np.searchsorted(controls, idx - 23)
        j = controls[rng.integers(0, pos)] if len(idx) else idx
        ratio = b.close.to_numpy()[j] / b.close.to_numpy()[idx]
        for kind, t, m in [("gap", idx, 1), ("control", j, ratio)]:
            yield dict(
                side=side,
                kind=kind,
                **outcomes(b, t, near.to_numpy()[idx] * m, far.to_numpy()[idx] * m, side),
            )


if __name__ == "__main__":
    rows = []
    for pair in surge.PAIRS:
        for h in pulse.STEPS:
            for row in replay(load(pair, h, False)):
                rows.append(dict(pair=pair, h=h, **row))
        print(pair, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/gaps.csv", index=False)
    df.to_json("src/wintrader/web/static/gaps.json", orient="records")
