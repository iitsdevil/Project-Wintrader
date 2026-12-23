"""Fixed shadow model. All inputs indexed at close, no future rows."""

import numpy as np
import pandas as pd

from wintrader.pulse import WINDOW


def signals(bars: pd.DataFrame) -> pd.DataFrame:
    r = bars.close.pct_change(fill_method=None)
    up = (r > 0).astype(float).where(r.notna())
    flow = 2 * bars.buy / bars.volume.replace(0, np.nan) - 1
    impact = (bars.high - bars.low) / bars.close / bars.quote.replace(0, np.nan)
    normal = impact.rolling(24).median()
    thin = (impact > normal).astype(float).where(normal.notna())
    pressure = (flow > 0).astype(float).where(flow.notna())

    def probability(state: pd.Series, size: int) -> pd.Series:
        # At t, the newest completed pair is state[t-1] -> up[t].
        previous = state.shift()
        result = pd.Series(np.nan, index=bars.index)
        valid = (previous + up).rolling(WINDOW).count() == WINDOW
        for i in range(size):
            match = previous.eq(i)
            n = match.rolling(WINDOW).sum()
            hits = (match & up.eq(1)).rolling(WINDOW).sum()
            use = state.eq(i) & valid
            result.loc[use] = (hits[use] + 50) / (n[use] + 100)
        return result

    return pd.DataFrame(
        dict(
            reference=probability(up, 2),
            flow=probability(up + 2 * pressure, 4),
            liquidity=probability(up + 2 * thin, 4),
            joint=probability(up + 2 * pressure + 4 * thin, 8),
            imbalance=flow,
            thin=thin,
            last=r,
        )
    )
