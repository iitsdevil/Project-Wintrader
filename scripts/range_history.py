"""Replay the adaptive range and the cards' current range on past candles.

Rules: docs/RESEARCH_LOG.md, amendment of 2026-12-17. Writes results/range_history.csv.
Run from the checkout root: python scripts/range_history.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from multiframe_direction_cost import PAIRS, UTC, read  # noqa: E402

from wintrader import pulse  # noqa: E402
from wintrader import range_trial as trial  # noqa: E402

MAIN = (UTC("2024-07-01"), UTC("2026-02-14"))
NEWER = (UTC("2026-11-15"), UTC("2026-12-17"))


def seconds(t: pd.Timestamp) -> int:
    return int(t.timestamp())


def closes(minutes: pd.DataFrame, step: int) -> pd.Series:
    """Closes of complete candles, indexed by close time in seconds."""
    g = minutes.c.resample(f"{step}s")
    out = g.last().where(g.count() == step // 60)
    out.index = (out.index - UTC("1970-01-01")) // pd.Timedelta(seconds=1) + step
    return out


def fetch(pair: str, horizon: str, start: int, end: int) -> pd.Series:
    """Closed candles from the exchange, indexed by close time in seconds."""
    step, rows, t = pulse.STEPS[horizon], [], start
    while t < end:
        r = requests.get("https://api.binance.com/api/v3/klines", timeout=15, params={
            "symbol": pair, "interval": horizon, "startTime": t * 1000,
            "endTime": end * 1000 - 1, "limit": 1000})
        r.raise_for_status()
        got = r.json()
        if not got:
            break
        rows += [(int(k[0]) // 1000 + step, float(k[4])) for k in got]
        t = rows[-1][0]
        time.sleep(0.1)
    s = pd.Series(dict(rows))
    return s.reindex(range(s.index[0], s.index[-1] + 1, step))


def both(close: pd.Series, pair: str, horizon: str, start: int, end: int) -> pd.DataFrame:
    """Both ranges at every close, each from bars up to that close only."""
    r = close.pct_change(fill_method=None)
    size = r.abs()
    scale = (sum(size.rolling(n).mean() for n in (8, 48, 192)) / 3).clip(lower=1e-8)
    scaled = (r / scale.shift()).rolling(529)
    old = r.rolling(pulse.WINDOW)
    d = pd.DataFrame({
        "pair": pair, "horizon": horizon, "origin": close.index, "price": close,
        "outcome": close.shift(-1),
        "old_low": close * (1 + old.quantile(0.1)), "old_high": close * (1 + old.quantile(0.9)),
        "new_low": close * (1 + (scaled.quantile(0.1) * scale).clip(lower=-0.999999)),
        "new_high": close * (1 + scaled.quantile(0.9) * scale)}).dropna()
    return d[(d.origin >= start) & (d.origin + pulse.STEPS[horizon] <= end)]


def self_test() -> None:
    """The fast replay must equal the live code, and later prices must not matter."""
    gen = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(gen.standard_t(3, 1500) * 0.004)),
                      index=np.arange(1500) * 3600)
    changed = close.copy()
    changed.iloc[1200:] *= 1.5
    a, b = (both(c, "X", "1h", 0, 10**9).set_index("origin") for c in (close, changed))
    for i in (800, 1000, 1199):
        t = close.index[i]
        live = trial.adaptive_range(close.iloc[i - trial.BARS + 1:i + 1])
        np.testing.assert_allclose(a.loc[t, ["new_low", "new_high"]].astype(float), live)
        card = pulse.estimate(close.iloc[:i + 1]).iloc[-1]
        np.testing.assert_allclose(a.loc[t, ["old_low", "old_high"]].astype(float),
                                   card.price * (1 + card[["low", "high"]].astype(float)))
        ranges = ["old_low", "old_high", "new_low", "new_high"]
        np.testing.assert_allclose(a.loc[t, ranges].astype(float), b.loc[t, ranges].astype(float))
    print("self test passed: same numbers as the live code, no future prices used", flush=True)


def main() -> None:
    self_test()
    start, end = map(seconds, MAIN)
    raw = {p: read(p) for p in PAIRS}
    late_start, late_end = map(seconds, NEWER)
    rows = []
    for h in trial.FRAMES:
        step = pulse.STEPS[h]
        past = pd.concat([both(closes(raw[p], step), p, h, start, end) for p in PAIRS])
        newer = pd.concat([both(fetch(p, h, late_start - 725 * step, late_end), p, h,
                                late_start, late_end) for p in PAIRS])
        a = trial.judge(past, h, list(PAIRS), start, end)
        b = trial.judge(newer, h, list(PAIRS), late_start, late_end)
        ok = bool(b["gain"] > 0 and 0.70 <= b["inside"] <= 0.90)
        for name, res, d in (("2024-07 to 2026-02", a, past), ("2026-11 to 2026-12", b, newer)):
            by = {p: ((x.outcome >= x.old_low) & (x.outcome <= x.old_high)).mean()
                  for p, x in d.groupby("pair")}
            width = {k: float(((d[f"{k}_high"] - d[f"{k}_low"]) / d.price).mean() * 100)
                     for k in ("old", "new")}
            rows.append({"horizon": h, "period": name, "candles": len(d),
                         "inside_now": res["inside_now"], "inside_new": res["inside"],
                         "score_gain": res["gain"], "gain_low": res["gain_low"],
                         "width_now_pct": width["old"], "width_new_pct": width["new"],
                         **{f"{p[:-4]}_now": by[p] for p in PAIRS},
                         **{f"{p[:-4]}_new": res["inside_by_coin"][p] for p in PAIRS},
                         "adopted": bool(a["passed"] and ok)})
    out = pd.DataFrame(rows)
    out.to_csv("results/range_history.csv", index=False, float_format="%.4f")
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()
